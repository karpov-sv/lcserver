"""Data sets brought by the user: light curves and spectra uploaded by hand,
shown and analysed beside what the archives returned.

The files are kept as they arrived, in the target's uploads/ folder, with a
manifest saying what each one is and what the user has said about it. The
step reads every file that is switched on and writes it out the way the
sources write theirs - one light curve table that the viewer splits into
series, and a spectrum per file in Angstrom and erg/s/cm2/A - so that nothing
downstream needs to know the data came from a person rather than an archive.
No step touches the originals: a re-run, a Clear or the info step's cleanup
removes only what was derived from them.

What a file holds, and how it is laid out, is read off the file itself.
Columns are found by name, units are taken where the file declares them, and
otherwise time systems and flux scales are judged by the size of the numbers.
Whatever the file leaves unsettled, the user can set by hand. The readers for
spectra and broadband points follow those of cmfgen_viewer.
"""

import json
import os
import re
import time
import warnings

import numpy as np

from astropy import units as u
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.units import UnitsWarning

from stdpipe import plots

from .. import surveys
from ..surveys import survey_source, get_output_files
from .aavso import AAVSO_BAND_NAMES, AAVSO_COLORS
from .utils import (SourceError, cleanup_paths, plot_with_errors, write_spectrum,
                    SPECTRUM_FLUX_UNIT)


# Where the originals live, inside the target folder, and what is said of them
UPLOADS_DIR = 'uploads'
MANIFEST_FILE = 'manifest.json'

# Big enough for any light curve or spectrum anyone would upload - a FRAM
# export of twelve thousand points is six megabytes as a VOTable - and small
# enough that a mistaken upload of an image cube is refused early
UPLOAD_MAX_BYTES = 10 * 1024 * 1024

# What a file may be taken as, and what the form calls each choice. 'auto'
# means as read off the file.
UPLOAD_TYPES = {
    'auto': 'Auto',
    'lightcurve': 'Light curve',
    'spectrum': 'Spectrum',
    'photometry': 'SED points',
}

# How the flux of a spectrum is to be read
UPLOAD_FLUX_MODES = {
    'auto': 'Auto',
    'absolute': 'Flux calibrated',
    'normalized': 'Normalised',
}

# The wavelength unit of a spectrum that does not declare its own
UPLOAD_WAVE_UNITS = {
    'auto': 'Auto',
    'Angstrom': 'Å',
    'nm': 'nm',
    'um': 'µm',
}

FITS_SUFFIXES = ('.fits', '.fit', '.fts', '.fits.gz', '.fit.gz')
VOTABLE_SUFFIXES = ('.vot', '.votable', '.xml')

# The output files: one light curve table for every uploaded light curve, and
# a spectrum or a set of broadband points per file, numbered as the manifest
# numbers the uploads
LC_FILE = 'uploads.vot'
SPECTRUM_PREFIX = 'uploads_spec_'
POINTS_PREFIX = 'uploads_phot_'

# The colours of the light curve series whose band is not one AAVSO names
LC_PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']


class UploadError(ValueError):
    """A file could not be read as what it was taken to be."""


# ------------------------------------------------------------------ manifest

def uploads_path(basepath):
    return os.path.join(basepath, UPLOADS_DIR)


def read_manifest(basepath):
    """The uploads of a target, as a list of entries, oldest first."""
    path = os.path.join(uploads_path(basepath), MANIFEST_FILE)

    try:
        with open(path) as fh:
            return json.load(fh).get('files', [])
    except (OSError, ValueError):
        return []


def write_manifest(basepath, entries):
    """Store the manifest, all at once, so that it is never seen half written."""
    folder = uploads_path(basepath)
    os.makedirs(folder, exist_ok=True)

    path = os.path.join(folder, MANIFEST_FILE)
    with open(path + '.tmp', 'w') as fh:
        json.dump({'files': entries}, fh, indent=1)
    os.replace(path + '.tmp', path)


def _safe_name(name):
    """A file name that is only a name, with nothing a shell or a URL minds."""
    name = os.path.basename(str(name or '')).strip() or 'upload'
    name = re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('._') or 'upload'
    return name[-100:]


def add_upload(basepath, name, chunks):
    """Store an uploaded file, and enter it in the manifest.

    `chunks` is an iterable of bytes - a Django UploadedFile's chunks(). The
    stored name carries the entry's number, so that two uploads of the same
    name keep apart. Returns the new entry.
    """
    entries = read_manifest(basepath)
    number = max([e['id'] for e in entries] + [0]) + 1

    stored = f'{number:03d}_{_safe_name(name)}'
    folder = uploads_path(basepath)
    os.makedirs(folder, exist_ok=True)

    size = 0
    with open(os.path.join(folder, stored), 'wb') as fh:
        for chunk in chunks:
            size += len(chunk)
            fh.write(chunk)

    label = os.path.basename(str(name or ''))
    for suffix in FITS_SUFFIXES + VOTABLE_SUFFIXES + ('.csv', '.txt', '.dat', '.ecsv', '.tsv'):
        if label.lower().endswith(suffix):
            label = label[:-len(suffix)]
            break

    entry = {
        'id': number,
        'file': stored,
        'name': os.path.basename(str(name or '')),
        'size': size,
        'uploaded': time.strftime('%Y-%m-%d %H:%M:%S'),
        'label': label or stored,
        'type': 'auto',
        'flux': 'auto',
        'wave_unit': 'auto',
        'band': '',
        'enabled': True,
        # What the step made of it, written by the step
        'summary': '',
    }

    write_manifest(basepath, entries + [entry])
    return entry


def remove_upload(basepath, number):
    """Forget an upload, and delete the file it was."""
    entries = read_manifest(basepath)

    for entry in entries:
        if entry['id'] == number:
            path = os.path.join(uploads_path(basepath), entry['file'])
            if os.path.exists(path):
                os.unlink(path)

    write_manifest(basepath, [e for e in entries if e['id'] != number])


# ------------------------------------------------------------------- reading

def _norm(name):
    """A column name reduced to lowercase words joined by underscores."""
    return re.sub(r'[^a-z0-9]+', '_', str(name).strip().lower()).strip('_')


def _find(table, candidates, exclude=()):
    """The first column whose name is one of the candidates, in their order."""
    names = {_norm(name): name for name in table.colnames if name not in exclude}

    for candidate in candidates:
        if candidate in names:
            return names[candidate]

    return None


def _numbers(column):
    """A column as floats, with what is masked or not a number as NaN."""
    try:
        values = np.ma.asarray(column, dtype=float)
        return np.ma.filled(values, np.nan)
    except (TypeError, ValueError):
        return None


def _is_numeric(table, name):
    column = table[name]
    return getattr(column, 'ndim', 1) == 1 and np.asarray(column).dtype.kind in 'iuf'


def _comment_header(path, ncols):
    """Column names from the last comment line before the data, if it has them.

    A text table with its names in a commented header - '# wavelength flux' -
    reads with astropy's guessing as col1, col2: the comment is skipped like
    any other. Taken here instead when it has exactly as many words as the
    table has columns. A comment of its own at the end of the header line, as
    cmfgen_viewer's photometry files have, is not a name.
    """
    last = None

    with open(path, encoding='utf-8-sig', errors='replace') as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped[0] in '#!':
                last = stripped.lstrip('#! ').split('#')[0]
                continue
            break

    if last:
        words = [_ for _ in re.split(r'[,;\s]+', last) if _]
        if len(words) == ncols and len(set(words)) == ncols:
            return words

    return None


def _read_numbers(path):
    """A block of numbers, with whatever follows a '#' on a line as its comment.

    What astropy's guessing does not take: lines commented with '!', as CMFGEN
    and its kind write them, or a comment at the end of each row, as
    cmfgen_viewer's photometry files name each point's band.
    """
    rows, comments = [], []

    with open(path, encoding='utf-8-sig', errors='replace') as fh:
        for line in fh:
            line, _, comment = line.partition('#')
            line = line.strip()
            if not line or line.startswith('!'):
                continue
            try:
                rows.append([float(_.replace('D', 'E').replace('d', 'e'))
                             for _ in re.split(r'[,;\s]+', line) if _])
                comments.append(comment.strip())
            except ValueError:
                continue

    width = max((len(_) for _ in rows), default=0)
    keep = [i for i, row in enumerate(rows) if len(row) == width]
    if width < 2 or len(keep) < 2:
        raise UploadError('not a table astropy can read, nor a block of numbers')

    table = Table(np.array([rows[i] for i in keep]),
                  names=[f'col{i + 1}' for i in range(width)])

    names = _comment_header(path, width)
    if names:
        table.rename_columns(table.colnames, names)

    if any(comments[i] for i in keep):
        table['comment'] = [comments[i] for i in keep]

    return table


def _read_text(path):
    try:
        table = Table.read(path, format='ascii', guess=True)
    except Exception:
        return _read_numbers(path)

    if all(re.match(r'col\d+$', name) for name in table.colnames):
        names = _comment_header(path, len(table.colnames))
        if names:
            table.rename_columns(table.colnames, names)
        else:
            with open(path, encoding='utf-8-sig', errors='replace') as fh:
                rows = [line for line in fh if line.strip() and line.lstrip()[0] not in '#!']
            if any('#' in line for line in rows):
                # Comments at the ends of the rows, which astropy took as data
                return _read_numbers(path)

    return table


def _wcs_wavelength(header, count):
    """The wavelength of each pixel of a 1-D spectrum, from its FITS header."""
    crval = header.get('CRVAL1')
    cdelt = header.get('CDELT1', header.get('CD1_1'))
    crpix = header.get('CRPIX1', 1.0)

    if crval is None or cdelt is None:
        raise UploadError('a spectrum stored as an image needs CRVAL1 and '
                          'CDELT1 (or CD1_1) to say where its pixels are')

    pixels = np.arange(count, dtype=float) + 1.0 - float(crpix)
    ctype = str(header.get('CTYPE1', '')).upper()

    if header.get('DC-FLAG') == 1:
        # IRAF's: the axis is linear in log10 of the wavelength
        return 10 ** (float(crval) + pixels * float(cdelt))
    if ctype.endswith('-LOG'):
        # The FITS standard's logarithmic axis (Greisen et al. 2006)
        return float(crval) * np.exp(pixels * float(cdelt) / float(crval))

    return float(crval) + pixels * float(cdelt)


def _image_spectrum(data, header):
    """A spectrum stored as an image, as a table of wavelength and flux.

    Either one row of flux whose wavelengths the header gives, or - with no
    wavelength in the header - rows of wavelength, flux and its error. IRAF's
    multispec keeps several versions of a spectrum one above another, the
    first of them being the spectrum proper.
    """
    array = np.squeeze(np.asarray(data, dtype=float))

    if array.ndim > 2:
        array = array.reshape(-1, array.shape[-1])

    wunit = header.get('CUNIT1') or None
    funit = header.get('BUNIT') or None

    if array.ndim == 1 or 'CRVAL1' in header:
        flux = array if array.ndim == 1 else array[0]
        table = Table({'wavelength': _wcs_wavelength(header, len(flux)), 'flux': flux})
    elif array.shape[0] in (2, 3) and array.shape[1] > 3:
        table = Table({'wavelength': array[0], 'flux': array[1]})
        if array.shape[0] == 3:
            table['flux_error'] = array[2]
    elif array.shape[1] in (2, 3) and array.shape[0] > 3:
        table = Table({'wavelength': array[:, 0], 'flux': array[:, 1]})
        if array.shape[1] == 3:
            table['flux_error'] = array[:, 2]
    else:
        raise UploadError(f'cannot tell the spectrum in an image of shape {array.shape}')

    _set_unit(table['wavelength'], wunit)
    for name in ('flux', 'flux_error'):
        if name in table.colnames:
            _set_unit(table[name], funit)

    return table


def _set_unit(column, unit):
    if not unit:
        return
    try:
        column.unit = u.Unit(str(unit).strip(), parse_strict='silent')
    except Exception:
        pass


def _read_fits(path):
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is None:
                continue

            if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
                return Table.read(hdu), hdu.header

            return _image_spectrum(hdu.data, hdu.header), hdu.header

    raise UploadError('the FITS file has no data in it')


def _explode(table):
    """A table of one row whose cells are arrays, as a table of their elements.

    How ESO's archive, among others, stores a spectrum: a single row, with the
    wavelength, the flux and its error each a whole array in one cell.
    """
    if len(table) != 1:
        return table

    arrays = [name for name in table.colnames
              if getattr(table[name], 'ndim', 1) > 1]

    if not arrays:
        return table

    length = max(table[name].shape[1] for name in arrays)
    out = Table()

    for name in arrays:
        if table[name].shape[1] == length:
            out[name] = np.asarray(table[name][0])
            out[name].unit = table[name].unit

    return out


def read_upload(path):
    """A file as a table, with the FITS header it came with if any."""
    lower = path.lower()

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UnitsWarning)

        try:
            if lower.endswith(FITS_SUFFIXES):
                table, header = _read_fits(path)
            elif lower.endswith(VOTABLE_SUFFIXES):
                table, header = Table.read(path, format='votable'), {}
            else:
                table, header = _read_text(path), {}
        except UploadError:
            raise
        except Exception as exc:
            raise UploadError(f'could not be read: {exc}') from exc

    table = _explode(table)

    if not len(table):
        raise UploadError('it has no rows')

    return table, header


# ----------------------------------------------------------- what a file is

# The names a column may go by, best first, as _norm() leaves them
MJD_NAMES = ('mjd', 'mjd_obs', 'hmjd', 'bmjd', 'mjd_utc', 'mjd_tdb', 'mjd_mid',
             'obs_mjd', 'mjdobs')
JD_NAMES = ('bjd', 'bjd_tdb', 'bjd_utc', 'hjd', 'hjd_utc', 'jd', 'jd_utc', 'jd_mid',
            'julian_date', 'obs_jd', 'rjd')
GENERIC_TIME_NAMES = ('time', 'date', 'obs_time', 'date_obs', 'dateobs', 'obs_date',
                      'datetime', 'timestamp', 'epoch', 't')
# A JD with a constant taken off, named for it: HJD-2450000, JD - 2400000
OFFSET_JD = re.compile(r'^[bhm]?jd_?(2[45]\d{5})$')
# Every name a time goes by, but 't' - too short to tell a light curve by
TIME_NAMES = MJD_NAMES + JD_NAMES + ('btjd', 'bkjd') + GENERIC_TIME_NAMES[:-1]

MAG_NAMES = ('mag', 'magnitude', 'mag_calib', 'mag_cal', 'm', 'vmag', 'mag_auto',
             'mag_aper', 'mag_psf')
MAG_ERR_NAMES = ('magerr', 'mag_err', 'mag_error', 'e_mag', 'emag', 'magnitude_err',
                 'magnitude_error', 'err', 'error', 'uncertainty', 'sigma', 'dmag',
                 'sigma_mag', 'magsig')
LC_FLUX_NAMES = ('flux', 'pdcsap_flux', 'sap_flux', 'flux_corr', 'rel_flux',
                 'norm_flux', 'normalized_flux', 'f')
LC_FLUX_ERR_NAMES = ('flux_err', 'flux_error', 'pdcsap_flux_err', 'sap_flux_err',
                     'e_flux', 'eflux', 'fluxerr', 'flux_corr_err', 'err', 'error',
                     'uncertainty', 'sigma')
BAND_NAMES = ('filter', 'band', 'passband', 'filt', 'flt', 'filter_name',
              'filtername', 'bandpass')
# Columns saying a point is good, and those saying it is only a limit
GOOD_NAMES = ('good', 'ok', 'valid', 'use', 'is_good')
LIMIT_NAMES = ('fainter_than', 'fainter', 'upper_limit', 'is_upper_limit',
               'is_limit', 'limit', 'uplim')

WAVE_NAMES = ('wavelength', 'wave', 'lambda', 'lam', 'wl', 'wavelength_air',
              'wavelength_vac', 'wave_air', 'wave_vac', 'awav', 'angstrom', 'ang')
SPEC_FLUX_NAMES = ('flux', 'flx', 'f_lambda', 'flambda', 'flux_density', 'fluxcal',
                   'flux_cal', 'flux_norm', 'norm_flux', 'normalized_flux',
                   'normalised_flux', 'norm', 'normalized', 'normalised', 'spec',
                   'spectrum', 'intensity', 'counts', 'f')
SPEC_ERR_NAMES = ('flux_error', 'flux_err', 'fluxerror', 'fluxerr', 'err_flux',
                  'eflux', 'e_flux', 'error', 'err', 'sigma', 'uncertainty', 'noise',
                  'err_norm')

# The broadband points of an SED, which need a width as well as a wavelength
# and are given away by it. Required by name, as cmfgen_viewer requires them:
# a third numeric column of a spectrum would otherwise be taken for a width.
PHOT_WAVE_NAMES = ('wavelength', 'lambda', 'lam', 'wave', 'wl', 'lambda_eff',
                   'wavelength_a', 'lambda_eff_a', 'wave_a')
PHOT_WIDTH_NAMES = ('bandwidth', 'band_width', 'bandpass_width', 'filter_width',
                    'width', 'fwhm', 'bandwidth_a', 'band_width_a', 'width_a')
PHOT_ERR_NAMES = ('flux_error', 'flux_err', 'fluxerror', 'eflux', 'e_flux',
                  'uncertainty', 'error', 'err')


def _headerless(table):
    return all(re.match(r'col\d+$', name) for name in table.colnames)


def _time_column(table, header):
    """The times of a table as MJD, and how they were read, or None.

    Taken from the first column that names a time and is mostly filled - an
    AAVSO export has an HJD column beside its JD, and leaves it empty. The
    system - JD, MJD, a JD less some constant - is read off the name where it
    says, and off the size of the numbers where it does not. Barycentric and
    heliocentric times are taken as they are: the minutes between them and a
    plain JD are below what the light curve viewer resolves.
    """
    order = MJD_NAMES + JD_NAMES + ('btjd', 'bkjd') + GENERIC_TIME_NAMES
    names = {_norm(name): name for name in table.colnames}

    candidates = [names[_] for _ in order if _ in names]
    candidates += [name for key, name in names.items() if OFFSET_JD.match(key)]

    for name in candidates:
        key = _norm(name)
        column = table[name]

        if isinstance(column, Time):
            return np.asarray(column.mjd, dtype=float), f"'{name}', as a time"

        if np.asarray(column).dtype.kind in 'US':
            try:
                strings = np.char.strip(np.asarray(column, dtype=str))
                return Time(strings).mjd, f"'{name}', as dates"
            except Exception:
                continue

        values = _numbers(column)
        if values is None or np.mean(np.isfinite(values)) < 0.5:
            continue

        median = np.nanmedian(values)
        match = OFFSET_JD.match(key)

        if match:
            return values + float(match.group(1)) - 2400000.5, f"'{name}', as JD - {match.group(1)}"
        if key == 'btjd' or (key == 'time' and 'BJDREFI' in header):
            ref = (float(header.get('BJDREFI', 2457000)) + float(header.get('BJDREFF', 0.0))
                   if 'BJDREFI' in header else 2457000.0)
            return values + ref - 2400000.5, f"'{name}', as BJD - {ref:g}"
        if key == 'bkjd':
            return values + 2454833.0 - 2400000.5, f"'{name}', as BJD - 2454833"
        if median > 2.3e6:
            return values - 2400000.5, f"'{name}', as JD"
        if key in MJD_NAMES:
            # Named so, whatever its size: DASCH's plates reach back to MJD 11000
            return values, f"'{name}', as MJD"
        if 3e4 < median < 1e5:
            if key in JD_NAMES:
                # A JD named as one but too small to be whole: JD - 2400000
                return values - 0.5, f"'{name}', as JD - 2400000"
            return values, f"'{name}', as MJD"
        if 1e3 < median < 2e4 and key in JD_NAMES:
            return values + 2450000.0 - 2400000.5, f"'{name}', as JD - 2450000"

    return None


def _phot_columns(table):
    """The columns of a table of broadband points, if it is one."""
    wave = _find(table, PHOT_WAVE_NAMES)
    width = _find(table, PHOT_WIDTH_NAMES)
    flux = _find(table, ('flux', 'flx', 'f_lambda', 'flambda', 'flux_density'))

    if wave and width and flux:
        return wave, width, flux

    return None


def detect_type(table, header):
    """What a table is: 'lightcurve', 'spectrum' or 'photometry'.

    A time beside a magnitude or a flux is a light curve; a wavelength with a
    width beside a flux is a set of broadband points; a wavelength alone with
    a flux is a spectrum. A table with no names at all is told by its first
    column: a light curve's times run to tens of thousands of days or more,
    which no wavelength in Angstrom reaches short of the mid-infrared.
    """
    if _headerless(table):
        first = _numbers(table[table.colnames[0]])
        median = np.nanmedian(first) if first is not None else np.nan

        if median > 2.3e6 or 3e4 < median < 1e5:
            return 'lightcurve'
        return 'spectrum'

    # By the names alone, so that a light curve whose times cannot be placed
    # is still taken for one, and says so, rather than drawn as a spectrum
    timed = any(_norm(_) in TIME_NAMES or OFFSET_JD.match(_norm(_)) for _ in table.colnames)
    if timed and (_find(table, MAG_NAMES) or _find(table, LC_FLUX_NAMES)
                  or any(_norm(_).startswith('mag') for _ in table.colnames)):
        return 'lightcurve'

    if _phot_columns(table):
        return 'photometry'

    return 'spectrum'


def _name_headerless(table, kind):
    """Names for the columns of a table that had none, as the kind lays them out."""
    if not _headerless(table):
        return table

    names = {'lightcurve': ['mjd', 'mag', 'magerr', 'filter'],
             'spectrum': ['wavelength', 'flux', 'flux_error'],
             'photometry': ['wavelength', 'bandwidth', 'flux', 'flux_error']}[kind]

    table = table.copy()
    for old, new in zip(list(table.colnames), names):
        table.rename_column(old, new)

    if kind == 'lightcurve':
        # Named mjd only to be found: what it is is still decided by its size
        table.rename_column('mjd', 'time')

    return table


# --------------------------------------------------------------- light curve

def _band_name(value):
    """A band as AAVSO abbreviates it, where it is one AAVSO names."""
    value = str(value).strip().rstrip('.')
    return AAVSO_BAND_NAMES.get(value, value)


def _is_flag(column):
    """Whether a column is of yes and no, rather than of values - ASAS-SN's
    'limit' is the limiting magnitude of each point, not a mark of one."""
    values = np.asarray(column)
    if values.dtype.kind in 'iuf':
        values = values[np.isfinite(values.astype(float))]
        return bool(np.all(np.isin(values, (0, 1))))
    return True


def _truthy(column):
    values = np.asarray(column)
    if values.dtype.kind == 'b':
        return values
    if values.dtype.kind in 'iuf':
        return np.nan_to_num(values.astype(float)) != 0
    return np.isin(np.char.lower(np.char.strip(values.astype(str))),
                   ('1', 'true', 't', 'yes', 'y'))


def read_lightcurve(table, header, entry, log):
    """A light curve, as a table of mjd, mag, magerr and filter."""
    table = _name_headerless(table, 'lightcurve')

    found = _time_column(table, header)
    if found is None:
        raise UploadError('no times it could place - a column named mjd, jd, hjd, '
                          'bjd, btjd, bkjd or JD-2450000, or one of times as JD, '
                          'MJD or dates')
    mjd, how = found
    notes = [f'time from {how}']

    good = np.isfinite(mjd)

    # Magnitudes, the column most often called mag; failing that any column
    # whose name begins with it that is not its error
    magcol = _find(table, MAG_NAMES) or next(
        (name for name in table.colnames
         if _norm(name).startswith('mag') and 'err' not in _norm(name)
         and 'sig' not in _norm(name)), None)

    if magcol is not None:
        raw = np.asarray(table[magcol])

        # A magnitude given as '<12.1' is a limit, which is how an AAVSO
        # export marks an observation of a star too faint to be seen
        if raw.dtype.kind in 'US':
            strings = np.char.strip(raw.astype(str))
            limits = np.char.startswith(strings, '<') | np.char.startswith(strings, '>')
            mag = np.array([float(_) if re.match(r'^[+-]?[\d.]+([eE][+-]?\d+)?$', _) else np.nan
                            for _ in strings])
        else:
            limits = np.zeros(len(table), bool)
            mag = _numbers(table[magcol])

        errcol = (_find(table, (f'e_{_norm(magcol)}', f'{_norm(magcol)}_err',
                                f'{_norm(magcol)}err', f'err_{_norm(magcol)}',
                                f'{_norm(magcol)}_error'))
                  or _find(table, MAG_ERR_NAMES, exclude=(magcol,)))
        err = _numbers(table[errcol]) if errcol else np.full(len(table), np.nan)
        notes.append(f"magnitudes from '{magcol}'" + (f", errors from '{errcol}'" if errcol else ', no errors'))
    else:
        fluxcol = _find(table, LC_FLUX_NAMES)
        if fluxcol is None:
            raise UploadError('no magnitude or flux column it could find - name one mag or flux')

        flux = _numbers(table[fluxcol])
        errcol = _find(table, LC_FLUX_ERR_NAMES, exclude=(fluxcol,))
        ferr = _numbers(table[errcol]) if errcol else np.full(len(table), np.nan)
        limits = np.zeros(len(table), bool)

        # A flux in physical units becomes an AB magnitude; anything else is
        # put on its own median, and the magnitudes are relative ones
        unit = getattr(table[fluxcol], 'unit', None)
        try:
            scale = (1.0 * unit).to_value(u.Jy) / 3631.0 if unit is not None else None
        except Exception:
            scale = None

        with np.errstate(invalid='ignore', divide='ignore'):
            if scale is not None:
                mag = -2.5 * np.log10(flux * scale)
                notes.append(f"AB magnitudes from the flux in '{fluxcol}' ({unit})")
            else:
                mag = -2.5 * np.log10(flux / np.nanmedian(flux[good & (flux > 0)]))
                notes.append(f"magnitudes relative to the median of the flux in '{fluxcol}'")
            err = 1.0857 * ferr / flux

    column = _find(table, LIMIT_NAMES)
    if column and _is_flag(table[column]):
        limits = limits | _truthy(table[column])

    if np.any(limits & good):
        notes.append(f'{int(np.sum(limits & good))} upper limits left out')

    good &= np.isfinite(mag) & ~limits

    # The quality the file itself records: a column saying a point is good,
    # as a FRAM export has, and AAVSO's validation flag, T being an
    # observation its validation failed
    for name in GOOD_NAMES:
        column = _find(table, (name,))
        if column:
            flagged = good & ~_truthy(table[column])
            if np.any(flagged):
                notes.append(f"{int(np.sum(flagged))} points that '{column}' marks bad left out")
            good &= _truthy(table[column])
            break

    column = _find(table, ('validation_flag', 'val_flag', 'valflag'))
    if column:
        failed = good & (np.char.strip(np.asarray(table[column]).astype(str)) == 'T')
        if np.any(failed):
            notes.append(f'{int(np.sum(failed))} points that failed AAVSO validation left out')
        good &= ~failed

    bandcol = _find(table, BAND_NAMES)
    if bandcol:
        bands = np.array([_band_name(_) for _ in np.asarray(table[bandcol]).astype(str)])
        notes.append(f"bands from '{bandcol}'")
    else:
        bands = np.full(len(table), str(entry.get('band') or '').strip())

    if entry.get('band') and bandcol:
        notes.append(f"the band set by hand is not used, as '{bandcol}' names one for each point")

    out = Table({'mjd': mjd[good], 'mag': mag[good], 'magerr': err[good],
                 'filter': bands[good].astype(str)})
    out.sort('mjd')

    return out, notes


# ------------------------------------------------------------------ spectrum

# Where no unit is given, a wavelength whose median is below this is taken as
# microns - nothing in Angstrom is that short
MICRON_BELOW = 50.0

# The unit a column says it is in by the end of its name: wave_nm, lambda(um)
NAME_UNITS = {'_nm': u.nm, '_um': u.micron, '_micron': u.micron,
              '_microns': u.micron, '_mum': u.micron, '_a': u.AA, '_aa': u.AA,
              '_ang': u.AA, '_angstrom': u.AA, '_angstroms': u.AA}


def _to_angstrom(column, values, entry, notes, what='wavelength'):
    """Wavelengths in Angstrom, as declared by the column or chosen by the user."""
    unit = getattr(column, 'unit', None)
    chosen = entry.get('wave_unit') or 'auto'
    named = next((_ for suffix, _ in NAME_UNITS.items()
                  if _norm(getattr(column, 'name', '')).endswith(suffix)), None)

    if chosen != 'auto':
        unit = u.Unit(chosen)
        notes.append(f'{what} taken as {chosen}, as set')
    elif unit is not None and str(unit):
        notes.append(f'{what} in {unit}')
    elif named is not None:
        unit = named
        notes.append(f'{what} in {unit}, as its column is named')
    elif np.nanmedian(values) < MICRON_BELOW:
        unit = u.micron
        notes.append(f'{what} without a unit, taken as microns from its size')
    else:
        unit = u.AA
        notes.append(f'{what} without a unit, taken as Angstrom')

    try:
        return (values * unit).to_value(u.AA, equivalencies=u.spectral())
    except u.UnitConversionError as exc:
        raise UploadError(f'the {what} unit {unit} is not a wavelength') from exc


def _detect_normalized(flux):
    """Whether a flux looks continuum normalised, as cmfgen_viewer judges it."""
    finite = flux[np.isfinite(flux)]

    if finite.size < 16:
        return False

    p10, median, p90 = np.percentile(finite, [10, 50, 90])
    return bool(0.2 <= median <= 2.5 and p10 > -1.0 and p90 < 3.5)


def _flux_scale(column, wavelength):
    """The factor taking a flux column to erg/s/cm2/A, or None where it has no
    physical unit, and the unit it had."""
    unit = getattr(column, 'unit', None)

    if unit is None or unit == u.dimensionless_unscaled or not str(unit):
        return None, None

    try:
        factor = (1.0 * unit).to_value(SPECTRUM_FLUX_UNIT,
                                       equivalencies=u.spectral_density(wavelength * u.AA))
    except u.UnitConversionError:
        return None, unit

    return np.broadcast_to(factor, np.shape(wavelength)), unit


def _spectrum_columns(table):
    """The columns of wavelength, of its log10 and of flux, those named so."""
    wavecol = _find(table, WAVE_NAMES)
    loglam = _find(table, ('loglam', 'log_lambda', 'log_wave'))
    fluxcol = _find(table, SPEC_FLUX_NAMES, exclude=(wavecol, loglam))

    if wavecol is None and loglam is None:
        wavecol = next((name for name in table.colnames
                        if ('wave' in _norm(name) or 'lambda' in _norm(name))
                        and _is_numeric(table, name)), None)
    if fluxcol is None:
        fluxcol = next((name for name in table.colnames
                        if 'flux' in _norm(name) and 'err' not in _norm(name)
                        and _is_numeric(table, name)), None)

    return wavecol, loglam, fluxcol


def read_spectrum(table, header, entry, log):
    """A spectrum, as a table of wavelength, flux and its error, and whether it
    is flux calibrated."""
    table = _name_headerless(table, 'spectrum')
    notes = []

    wavecol, loglam, fluxcol = _spectrum_columns(table)

    if (wavecol is None and loglam is None) or fluxcol is None:
        numeric = [name for name in table.colnames if _is_numeric(table, name)]
        if len(numeric) < 2:
            raise UploadError('no wavelength and flux columns it could find')
        wavecol, fluxcol = numeric[:2]
        loglam = None
        notes.append(f"no columns named for wavelength and flux - '{wavecol}' and "
                     f"'{fluxcol}' taken as them")

    if loglam is not None and wavecol is None:
        wavelength = 10 ** _numbers(table[loglam])
        notes.append(f"wavelength from '{loglam}', as log10 of Angstrom")
    else:
        wavelength = _to_angstrom(table[wavecol], _numbers(table[wavecol]), entry, notes)

    flux = _numbers(table[fluxcol])

    errcol = _find(table, SPEC_ERR_NAMES, exclude=(wavecol, fluxcol, loglam))
    ivarcol = _find(table, ('ivar', 'inverse_variance'))
    if errcol:
        error = _numbers(table[errcol])
    elif ivarcol:
        with np.errstate(divide='ignore', invalid='ignore'):
            error = 1.0 / np.sqrt(_numbers(table[ivarcol]))
    else:
        error = None

    good = np.isfinite(wavelength) & np.isfinite(flux) & (wavelength > 0)
    wavelength, flux = wavelength[good], flux[good]
    error = error[good] if error is not None else None

    if len(wavelength) < 2:
        raise UploadError('fewer than two usable points')

    order = np.argsort(wavelength)
    wavelength, flux = wavelength[order], flux[order]
    error = error[order] if error is not None else None

    scale, unit = _flux_scale(table[fluxcol], wavelength)
    chosen = entry.get('flux') or 'auto'

    if chosen == 'auto':
        if scale is not None:
            mode = 'absolute'
        elif unit is not None:
            # A unit, but not a flux: detector counts, or ADU
            mode = 'counts'
        else:
            mode = 'normalized' if _detect_normalized(flux) else 'absolute'
    else:
        mode = chosen

    if mode == 'absolute':
        if scale is not None:
            flux = flux * scale
            error = error * scale if error is not None else None
            notes.append(f"flux in '{fluxcol}' ({unit}), as erg/s/cm2/A")
        else:
            notes.append(f"flux in '{fluxcol}' without a unit, taken as erg/s/cm2/A")
        calibrated = True
    elif mode == 'normalized':
        notes.append(f"flux in '{fluxcol}' taken as continuum normalised")
        calibrated = False
    else:
        median = np.nanmedian(flux)
        if median:
            flux = flux / median
            error = error / median if error is not None else None
        notes.append(f"flux in '{fluxcol}' ({unit}) is not calibrated, and is put on its median")
        calibrated = False

    out = Table({'wavelength': wavelength, 'flux': flux})
    if error is not None:
        out['flux_error'] = error
        notes.append(f"errors from '{errcol or ivarcol}'")

    return out, calibrated, notes


def read_photometry(table, header, entry, log):
    """Broadband points of an SED, as a table of wavelength, bandwidth, flux,
    its error and a comment."""
    table = _name_headerless(table, 'photometry')
    columns = _phot_columns(table)

    if columns is None:
        raise UploadError('SED points need columns named for their wavelength, '
                          'the width of their band and their flux')

    wavecol, widthcol, fluxcol = columns
    notes = []

    wavelength = _to_angstrom(table[wavecol], _numbers(table[wavecol]), entry, notes)

    # The width in the unit of the wavelength, where it declares none of its own
    width_column = table[widthcol]
    if getattr(width_column, 'unit', None) is None and getattr(table[wavecol], 'unit', None) is not None:
        width_column = width_column.copy()
        width_column.unit = table[wavecol].unit
    width = _to_angstrom(width_column, _numbers(table[widthcol]), entry, [], 'bandwidth')

    flux = _numbers(table[fluxcol])
    errcol = _find(table, PHOT_ERR_NAMES, exclude=(wavecol, widthcol, fluxcol))
    error = _numbers(table[errcol]) if errcol else np.full(len(table), np.nan)

    scale, unit = _flux_scale(table[fluxcol], wavelength)
    if scale is not None:
        flux, error = flux * scale, error * scale
        notes.append(f"flux in '{fluxcol}' ({unit}), as erg/s/cm2/A")
    else:
        notes.append(f"flux in '{fluxcol}' taken as erg/s/cm2/A")

    good = np.isfinite(wavelength) & np.isfinite(flux) & (wavelength > 0)

    column = _find(table, ('enabled',))
    if column:
        disabled = good & ~_truthy(table[column])
        if np.any(disabled):
            notes.append(f'{int(np.sum(disabled))} points switched off in the file left out')
        good &= _truthy(table[column])

    column = _find(table, ('comment', 'comments', 'band', 'filter'))
    comment = (np.asarray(table[column]).astype(str) if column
               else np.full(len(table), ''))

    if not np.any(good):
        raise UploadError('no usable points')

    out = Table({'wavelength': wavelength[good], 'bandwidth': width[good],
                 'flux': flux[good], 'flux_error': error[good],
                 'comment': comment[good]})
    out.sort('wavelength')

    return out, notes


# ------------------------------------------ a look at a file, for the viewer

def _listed(values):
    return [float(_) if np.isfinite(_) else None for _ in np.asarray(values, dtype=float)]


def quick_look(path):
    """What a file holds, read as an upload of it would be and laid out for a
    plot: a light curve, a spectrum or SED points. None for any other table,
    and for a FITS image that is a picture rather than a spectrum."""
    if path.lower().endswith(FITS_SUFFIXES):
        with fits.open(path, memmap=False) as hdul:
            hdu = next((_ for _ in hdul if _.data is not None), None)
            if hdu is None:
                return None
            if hdu.is_image and min(np.squeeze(hdu.data).shape or (0,)) > 4:
                return None

    table, header = read_upload(path)
    kind = detect_type(table, header)
    entry = {'label': '', 'band': '', 'flux': 'auto', 'wave_unit': 'auto'}
    quiet = lambda *args, **kwargs: None

    if kind == 'lightcurve':
        if _find(table, WAVE_NAMES):
            # Spectra taken at many times, one under another
            return None

        lc, notes = read_lightcurve(table, header, entry, quiet)
        if not len(lc):
            return None

        series = [{'name': band or 'no band',
                   'x': _listed(lc['mjd'][lc['filter'] == band]),
                   'y': _listed(lc['mag'][lc['filter'] == band]),
                   'err': _listed(lc['magerr'][lc['filter'] == band])}
                  for band in dict.fromkeys(lc['filter'])]
        return {'kind': 'Light curve', 'xlabel': 'MJD', 'ylabel': 'Magnitude',
                'reversed': True, 'mode': 'markers', 'series': series, 'notes': notes}

    if kind == 'spectrum':
        if not _headerless(table):
            wavecol, loglam, fluxcol = _spectrum_columns(table)
            if (wavecol is None and loglam is None) or fluxcol is None:
                return None

        spectrum, calibrated, notes = read_spectrum(table, header, entry, quiet)
        series = [{'name': 'Flux', 'x': _listed(spectrum['wavelength']),
                   'y': _listed(spectrum['flux']),
                   'err': (_listed(spectrum['flux_error'])
                           if 'flux_error' in spectrum.colnames else None)}]
        return {'kind': 'Spectrum', 'xlabel': 'Wavelength, \u00c5',
                'ylabel': 'Flux, erg/s/cm\u00b2/\u00c5' if calibrated else 'Normalised flux',
                'reversed': False, 'mode': 'lines', 'series': series, 'notes': notes}

    points, notes = read_photometry(table, header, entry, quiet)
    series = [{'name': 'Flux', 'x': _listed(points['wavelength']),
               'y': _listed(points['flux']), 'err': _listed(points['flux_error']),
               'xerr': _listed(points['bandwidth'] / 2)}]
    return {'kind': 'SED points', 'xlabel': 'Wavelength, \u00c5',
            'ylabel': 'Flux, erg/s/cm\u00b2/\u00c5', 'reversed': False, 'log': True,
            'mode': 'markers', 'series': series, 'notes': notes}


# ------------------------------------------------------------------- the step

def lc_series(table):
    """The bands the viewer shows of the uploaded light curves: one per file
    and band, named for both, in the order they were uploaded."""
    if 'series' not in table.colnames:
        return []

    names = list(dict.fromkeys(np.asarray(table['series']).astype(str)))
    filters = {}
    for series, band in zip(np.asarray(table['series']).astype(str),
                            np.asarray(table['filter']).astype(str)):
        filters.setdefault(series, band)

    return [surveys.band(name, 'mag', 'magerr', surveys.BAND_NATIVE,
                         filter_column='series', filter_value=name,
                         color=AAVSO_COLORS.get(filters[name]) or LC_PALETTE[i % len(LC_PALETTE)],
                         note='uploaded')
            for i, name in enumerate(names)]


def spectrum_labels(basepath):
    """What each uploaded spectrum is called, by its number."""
    return {str(e['id']): e.get('label') or e['name'] for e in read_manifest(basepath)}


@survey_source(
    name='User data',
    short_name='User',
    state_acquiring='reading uploaded data',
    state_acquired='uploaded data read',
    log_file='uploads.log',
    output_files=['uploads.log', LC_FILE, 'uploads_lc.png', 'uploads_spec.png',
                  SPECTRUM_PREFIX + '*.vot', POINTS_PREFIX + '*.vot'],
    button_text='Re-read uploaded files',
    help_text='Light curves and spectra uploaded by hand',
    order=95,
    kind=surveys.KIND_PHOTOMETRY,
    extra_kinds=[surveys.KIND_SPECTROSCOPY],
    data_files=[LC_FILE, SPECTRUM_PREFIX + '*.txt', POINTS_PREFIX + '*.txt'],
    votable_file=LC_FILE,
    lc_bands=lc_series,
    lc_mode='magnitude',
    lc_color='#555555',
    spectrum_files=SPECTRUM_PREFIX + '*.txt',
    spectrum_points=POINTS_PREFIX + '*.txt',
    spectrum_labels=spectrum_labels,
    template_layout='complex',
    main_plot='uploads_lc.png',
    additional_plots=['uploads_spec.png'],
    panel_template='uploads_panel.html',
    section_last=True,
)
def target_uploads(config, basepath=None, verbose=True, show=False):
    """Read every uploaded file that is switched on, and write it out as the
    sources write theirs."""
    log = (verbose if callable(verbose) else print) if verbose else lambda *args, **kwargs: None

    # Every derived file, whatever is uploaded now: a file deleted since the
    # last run leaves its spectrum behind otherwise
    cleanup_paths([_ for _ in get_output_files('uploads') if _ != 'uploads.log'],
                  basepath=basepath)
    cleanup_paths([SPECTRUM_PREFIX + '*.txt', POINTS_PREFIX + '*.txt'], basepath=basepath)

    entries = read_manifest(basepath)

    if not entries:
        log('Nothing uploaded')
        return

    lightcurves = []
    spectra = []
    failed = []

    for entry in entries:
        path = os.path.join(uploads_path(basepath), entry['file'])
        title = (entry['name'] if entry['name'].startswith(entry['label'])
                 else f"{entry['name']} ({entry['label']})")

        if not entry.get('enabled', True):
            log(f'{title}: switched off')
            continue

        log(f'{title}:')

        try:
            if not os.path.exists(path):
                raise UploadError('the file is gone from the uploads folder')

            table, header = read_upload(path)
            kind = entry.get('type') or 'auto'
            detected = detect_type(table, header)

            if kind == 'auto':
                kind = detected
                log(f'  read as {UPLOAD_TYPES[kind].lower()}')
            else:
                log(f'  read as {UPLOAD_TYPES[kind].lower()}, as set'
                    + (f' - it looks like {UPLOAD_TYPES[detected].lower()}' if kind != detected else ''))

            if kind == 'lightcurve':
                lc, notes = read_lightcurve(table, header, entry, log)
                if not len(lc):
                    raise UploadError('no usable points')

                lc['series'] = [f"{entry['label']} {band}".strip() for band in lc['filter']]
                lightcurves.append(lc)

                bands = list(dict.fromkeys(lc['filter']))
                summary = (f"light curve, {len(lc)} points in "
                           + (', '.join(_ or 'no band' for _ in bands)))

            elif kind == 'spectrum':
                spectrum, calibrated, notes = read_spectrum(table, header, entry, log)
                name = f"{SPECTRUM_PREFIX}{entry['id']}"
                write_spectrum(spectrum, basepath, name, calibrated=calibrated)
                spectra.append((entry, spectrum, calibrated, 'line'))

                summary = (f"{'flux calibrated' if calibrated else 'normalised'} spectrum, "
                           f"{len(spectrum)} points, "
                           f"{spectrum['wavelength'].min():.0f}-{spectrum['wavelength'].max():.0f} A")
                notes.append(f'written to file:{name}.vot')

            else:
                points, notes = read_photometry(table, header, entry, log)
                name = f"{POINTS_PREFIX}{entry['id']}"
                write_spectrum(points, basepath, name, calibrated=True)
                spectra.append((entry, points, True, 'points'))

                summary = f'SED points, {len(points)} of them'
                notes.append(f'written to file:{name}.vot')

            for note in notes:
                log(f'  {note}')
            log(f'  {summary}')

            entry['summary'] = summary

        except UploadError as exc:
            log(f'  could not be read: {exc}')
            entry['summary'] = f'could not be read: {exc}'
            failed.append(entry['name'])

        log()

    write_manifest(basepath, entries)

    if lightcurves:
        from astropy.table import vstack

        lc = vstack(lightcurves, metadata_conflicts='silent')
        lc.sort('mjd')
        lc.write(os.path.join(basepath, LC_FILE), format='votable', overwrite=True)
        lc.write(os.path.join(basepath, LC_FILE.replace('.vot', '.txt')),
                 format='ascii.commented_header', overwrite=True)
        log(f'{len(lc)} light curve points written to file:{LC_FILE}')

        _plot_lightcurves(lc, os.path.join(basepath, 'uploads_lc.png'), config, show)

    if spectra:
        _plot_spectra(spectra, os.path.join(basepath, 'uploads_spec.png'), config, show)

    if failed and not lightcurves and not spectra:
        raise SourceError(f"none of the uploaded files could be read: {', '.join(failed)}")


def _plot_lightcurves(lc, filename, config, show=False):
    with plots.figure_saver(filename, figsize=(12, 4), show=show) as fig:
        ax = fig.add_subplot(1, 1, 1)
        times = Time(lc['mjd'], format='mjd').datetime

        for band in lc_series(lc):
            idx = np.asarray(lc['series']).astype(str) == band['filter_value']
            plot_with_errors(ax, times[idx], lc['mag'][idx], lc['magerr'][idx],
                             color=band['color'], label=band['label'])

        ax.invert_yaxis()
        ax.grid(alpha=0.2)
        ax.legend(fontsize='small')
        ax.set_ylabel('Magnitude')
        ax.set_xlabel('Time')
        ax.set_title(f"{config.get('target_name', '')} - uploaded light curves")


def _plot_spectra(spectra, filename, config, show=False):
    """Every uploaded spectrum on its own median, the calibrated ones in f_lambda
    and the normalised ones as they are, one above the other."""
    with plots.figure_saver(filename, figsize=(8, 4), show=show) as fig:
        ax = fig.add_subplot(1, 1, 1)

        for i, (entry, data, calibrated, draw) in enumerate(spectra):
            flux = np.asarray(data['flux'], dtype=float)
            median = np.nanmedian(flux) if calibrated else 1.0
            color = LC_PALETTE[i % len(LC_PALETTE)]

            if draw == 'line':
                ax.plot(data['wavelength'], flux / (median or 1.0), '-', lw=0.7,
                        color=color, label=entry['label'])
            else:
                ax.errorbar(data['wavelength'], flux / (median or 1.0),
                            xerr=np.asarray(data['bandwidth']) / 2,
                            yerr=np.asarray(data['flux_error']) / (median or 1.0),
                            fmt='o', ms=4, color=color, label=entry['label'])

        ax.grid(alpha=0.2)
        ax.legend(fontsize='small')
        ax.set_xlabel('Wavelength, A')
        ax.set_ylabel('Flux, relative to median')
        ax.set_title(f"{config.get('target_name', '')} - uploaded spectra")
