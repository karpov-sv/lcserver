"""Gaia spectra and epoch photometry.

The mean XP and RVS spectra and the per-transit photometry of the Gaia source
the info step settled on - DR4 where it has them, DR3 where it does not.

A step of its own rather than part of the info step because of where DR4 keeps
them. VizieR has no DR4 yet, and the mission archive's TAP service holds only
the catalogue: the spectra and the epoch data are served by its DataLink alone,
which at the time of writing answers one request in two or three, after a
minute or two, and drops the rest. The info step is the one every other source
waits on, and was not to wait on that.
"""

import os
import re
import time
from io import BytesIO

import numpy as np
import requests

from astropy.table import Table

# STDPipe
from stdpipe import plots

from .. import surveys
from ..surveys import survey_source, get_output_files, KIND_PHOTOMETRY, KIND_SPECTROSCOPY
from . import cds
from .info import (_number, _gaia_dr4_query, _plot_epoch_photometry,
                   GAIA_COLOURS)
from .utils import (SourceError, cleanup_paths, cached_votable_query,
                    write_spectrum, log_bands, log_conversion, assumed_color,
                    gaia_g_to_g, GAIA_G_TO_G_FORMULA, GAIA_G_TO_G_RANGE,
                    GAIA_G_TO_G_SIGMA)


# Gaia timestamps are barycentric JD in TCB, counted from 2010-01-01
GAIA_MJD0 = 2455197.5 - 2400000.5

# Cone radius for the DR3 epoch photometry, in arcsec
GAIA_EPPHOT_SR = 5.0

# The sampled XP spectra, as Vizier serves them, and the radius to look in
GAIA_XP_CATALOGUE = 'I/355/xpsample'
GAIA_XP_SR = 5.0

# Vizier serves the XP spectra in W/nm/m2 against wavelengths in nm, where
# every spectrum here is written in erg/s/cm2/A against Angstrom. A watt is
# 1e7 erg/s, a square metre 1e4 cm2 and a nanometre 10 Angstrom, so the flux
# is a hundred times what the catalogue says. GaiaXPy samples the coefficients
# onto the same units, for both releases.
GAIA_XP_TO_CGS = 100.0
GAIA_XP_TO_ANGSTROM = 10.0

# Where the DR3 sampled spectrum was not published - most sources, as it was
# for some 34 million of the 220 million with XP coefficients - it is sampled
# here from the coefficients, as the archive sampled its own. Two services hold
# them: the TAP service at AIP, which mirrors the release table, and the
# mission archive's DataLink. They agree value for value, and the spectrum
# sampled from them without truncation is the archive's sampled one to the
# float32 precision it is stored at.
GAIA_XP_COEFFICIENT_SERVERS = ['https://gaia.aip.de/tap/sync',
                               'https://gea.esac.esa.int/data-server/data']
GAIA_XP_TIMEOUT = (10, 60)

# The wavelengths, in nm, the DR3 archive's sampled spectra are given at. DR4
# publishes no sampled spectra, and GaiaXPy would sample its coefficients every
# nanometre; they are put on this grid too, which is twice as fine as anything
# the basis functions resolve, so that the two releases' spectra read alike.
GAIA_XP_SAMPLING = np.arange(336, 1021, 2)

# The RVS mean spectra, as Vizier serves them, and the radius to look in.
#
# Gaia's third instrument, a narrow window around the calcium triplet that the
# radial velocities are measured from. It complements the XP spectra above
# rather than repeating them: those cover the whole optical at a resolving
# power of a few tens, which is a colour rather than a spectrum, where this
# covers 24 nm at eleven and a half thousand, and lines are lines.
GAIA_RVS_CATALOGUE = 'I/355/rvsmean'
GAIA_RVS_SR = 5.0

# Nanometres as both releases serve them, into the Angstrom every spectrum here
# is written in. The flux is not converted at all: the mission publishes these
# divided by their own continuum, so there is no flux scale to put them on.
GAIA_RVS_TO_ANGSTROM = 10.0

# The calcium triplet, in nm, which is why the window is where it is
GAIA_RVS_CA_TRIPLET = (849.8, 854.2, 866.2)

# DR4 publishes a mean RVS spectrum for far more stars than DR3 did - down to
# where it is noise and nothing else: a G = 16 star's, at a signal to noise of
# 3.6, has errors of a quarter of the continuum and no calcium triplet to be
# seen. It costs a couple of minutes of the DataLink to fetch, so by default it
# is asked for only where the catalogue's signal to noise says there is
# something in it. The step's form takes another limit, 0 to fetch it always.
GAIA_RVS_MIN_SNR = 10.0

# The mission archive's DataLink, the one place DR4's spectra and epoch data
# are served from. Its replies come after a minute or more - two and a half
# have been seen for one mean RVS spectrum - and the read timeout is set to
# wait that out. Most of its failures are a connection dropped after ten
# seconds rather than a reply that never comes, so those are asked again.
GAIA_DATALINK = 'https://gea.esac.esa.int/data-server/data'
GAIA_DATALINK_TIMEOUT = (10, 240)
GAIA_DATALINK_TRIES = 4
GAIA_DATALINK_PAUSE = 3

# Per band: name, and the columns holding its time, magnitude, flux, flux error
# and the flag raised when the variability analysis rejected the measurement -
# as Vizier serves DR3
GAIA_EPPHOT_BANDS = [
    ('G',  'TimeG',  'Gmag',  'FG',  'e_FG',  'GrVFlag'),
    ('BP', 'TimeBP', 'BPmag', 'FBP', 'e_FBP', 'BPrVFlag'),
    ('RP', 'TimeRP', 'RPmag', 'FRP', 'e_FRP', 'RPrVFlag'),
]


# The same for DR4, which the DataLink serves one transit to a row: the band,
# and the prefix of its columns
GAIA_EPPHOT_DR4_BANDS = [('G', 'g'), ('BP', 'bp'), ('RP', 'rp')]

# How far from the median, in robust standard deviations, a DR4 measurement is
# said in the log to be. Said and not removed: an outburst is as far from the
# median as a neighbour's light.
GAIA_EPPHOT_FAR = 5.0

# DR4 has no rejected_by_photometry or rejected_by_variability, as DR3 had. The
# nearest is in phot_ccd_proc_flags, twelve per transit - SM, AF1 to AF9, BP,
# RP - of which bit 7 is "rejected in the source accumulation process": what
# the mission left out of the star's mean as an outlier. It still contributes
# to the per-transit flux, which is why it is here to be applied. On the BP or
# RP element it is taken as DR3's rejection was; G is the average of nine AF
# CCDs, one of which being rejected says little about the transit, so G is
# kept whole. Transits with no flux at all come as NaN already.
# (Gaia DR4 documentation, 25.12.1 epoch_photometry.)
GAIA_EPPHOT_DR4_CCD = {'BP': 10, 'RP': 11}
GAIA_EPPHOT_DR4_REJECTED = 1 << 7


def _log_function(verbose):
    return (verbose if callable(verbose) else print) if verbose else lambda *args, **kwargs: None


def _datalink(retrieval_type, source_id, release, log, structure='DATAMODEL_STANDARD',
              archive=False):
    """What the DataLink holds of one kind for one source, as VOTable bytes.

    Or, with `archive`, as the zip of VOTables a product of many tables comes
    in - the epoch RVS spectra, one to a transit. None where it holds nothing
    - it says so with an empty body. Raises
    SourceError where it could not be got: the connection dropped on every
    try, the wait ran out, or the service answered with an error page.
    """
    params = {'RETRIEVAL_TYPE': retrieval_type, 'ID': int(source_id),
              'RELEASE': f'Gaia {release}', 'FORMAT': 'votable',
              'DATA_STRUCTURE': structure}
    reason = None

    for attempt in range(GAIA_DATALINK_TRIES):
        if attempt:
            log(f"  {reason} - asking again ({attempt + 1} of {GAIA_DATALINK_TRIES})")
            time.sleep(GAIA_DATALINK_PAUSE)

        start = time.time()

        try:
            res = requests.get(GAIA_DATALINK, params=params,
                               timeout=GAIA_DATALINK_TIMEOUT)
        except (requests.ConnectTimeout, requests.ReadTimeout) as e:
            # Waited out already, or not there at all: asking again would only
            # wait as long once more
            raise SourceError(f"the Gaia DataLink did not answer - {type(e).__name__}")
        except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
            reason = f"the Gaia DataLink dropped the connection after {time.time() - start:.0f} s"
            continue

        if res.status_code != 200:
            # An error page in HTML, with the reason in a line of its own
            found = re.search(r'Message:\s*([^<]+)', res.text)
            raise SourceError(f"the Gaia DataLink answered {res.status_code}"
                              + (f" - {found.group(1).strip()}" if found else ''))

        if not res.content.strip():
            return None

        if not (b'<VOTABLE' in res.content[:2000]
                or (archive and res.content[:2] == b'PK')):
            raise SourceError("the Gaia DataLink answered with something "
                              "other than a VOTable")

        log(f"  {retrieval_type} for Gaia {release} {source_id} in {time.time() - start:.0f} s")

        return res.content

    raise SourceError(reason)


def _votable(content):
    """The table in a DataLink reply, or None where it has no rows."""
    table = Table.read(BytesIO(content), format='votable')
    return table if len(table) else None


def _xp_coefficients(source_id, log=None):
    """The XP coefficients of one Gaia DR3 source, as a table row, or None
    where the service asked has none."""
    def call(server):
        if 'gaia.aip.de' in server:
            res = requests.post(server, timeout=GAIA_XP_TIMEOUT, data={
                'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'votable',
                'QUERY': "SELECT * FROM gaiadr3.xp_continuous_mean_spectrum "
                         f"WHERE source_id = {int(source_id)}"})
        else:
            res = requests.get(server, timeout=GAIA_XP_TIMEOUT, params={
                'RETRIEVAL_TYPE': 'XP_CONTINUOUS', 'ID': int(source_id),
                'RELEASE': 'Gaia DR3', 'FORMAT': 'votable',
                'DATA_STRUCTURE': 'DATAMODEL_GAIA'})
        res.raise_for_status()

        # A refused query is a VOTable too, which would read as no rows
        if b'QUERY_STATUS" value="ERROR"' in res.content:
            raise cds.Refused("the query was refused")

        # The DataLink answers a source it has nothing for with an empty body
        if not res.content.strip():
            return None

        table = Table.read(BytesIO(res.content), format='votable')

        return table[0] if len(table) else None

    return cds.ask(GAIA_XP_COEFFICIENT_SERVERS, call, 'Gaia DR3 XP coefficients',
                   log=log, key='gaiadr3_xp_continuous')


def _xp_sampled(row, source_id, release='dr3'):
    """The spectrum the XP coefficients describe, at the archive's sampling.

    Without truncation, which the archive's sampled spectra did not use either:
    the higher-order coefficients carry little signal, but leaving them out
    gives a different spectrum from the published one. For DR4 GaiaXPy also
    applies the release's coefficient correction, as it does by default.
    """
    import contextlib
    import pandas as pd
    import matplotlib

    # GaiaXPy turns on LaTeX for all text when imported, and every plot drawn
    # after it in the worker would then go through latex - which fails on the
    # first label with an ampersand. Its settings are put back as they were.
    with matplotlib.rc_context():
        from gaiaxpy import calibrate

    record = {'source_id': int(source_id)}
    for name in row.colnames:
        if name.lower() in ('source_id', 'datalinkid'):
            continue

        value = row[name]
        if np.ndim(value):
            value = np.ma.filled(np.ma.asarray(value, dtype=float), np.nan)
        record[name.lower()] = value

    # GaiaXPy reports its progress on the console, which here is a worker's log
    with open(os.devnull, 'w') as null, \
            contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
        spectra, sampling = calibrate(pd.DataFrame([record]),
                                      sampling=GAIA_XP_SAMPLING,
                                      truncation=False, save_file=False,
                                      release=release)

    return Table({
        'wavelength': np.asarray(sampling, dtype=float),
        'flux': np.asarray(spectra['flux'].iloc[0], dtype=float),
        'flux_error': np.asarray(spectra['flux_error'].iloc[0], dtype=float),
    })


def _cached_datalink(cache_name, basepath, log, description, refresh,
                     retrieval_type, source_id, release):
    """A DataLink reply through the cache, as a table, or None for nothing.

    Kept as the bytes it came in, the reply being the archive's own answer.
    A failure raises SourceError and reaches no cache.
    """
    with cached_votable_query(cache_name, basepath, log, description,
                              refresh=refresh, raw=True) as cache:
        if not cache.hit:
            content = _datalink(retrieval_type, source_id, release, log)

            if content is not None and _votable(content) is not None:
                cache.save(content)
            else:
                cache.save_empty()

        content = cache.data

    return _votable(content) if content else None


def _dr4_status(source4, basepath, log, refresh):
    """What DR4 says it has for the source: its RVS signal to noise, whether
    it has XP spectra, and how many calibrated epochs of photometry. A row, or
    None where nothing could be said. A few seconds of the TAP service, which
    spares a couple of minutes of the DataLink for each product not there."""
    with cached_votable_query(f"gaiadr4_avail_{source4}.vot", basepath, log,
                              'Gaia DR4 spectra available', refresh=refresh) as cache:
        if not cache.hit:
            table = _gaia_dr4_query(
                "SELECT g.source_id, g.grvs_mag, g.rvs_spec_sig_to_noise, "
                "x.bp_n_transits, x.rp_n_transits, "
                "p.phot_g_n_cal, p.phot_bp_n_cal, p.phot_rp_n_cal "
                "FROM gaiadr4.gaia_source AS g "
                "LEFT OUTER JOIN gaiadr4.xp_summary AS x ON x.source_id = g.source_id "
                "LEFT OUTER JOIN gaiadr4.all_source_photometry AS p "
                "ON p.source_id = g.source_id "
                f"WHERE g.source_id = {int(source4)}",
                'Gaia DR4 spectra available', log=log, key='gaiadr4.xp_summary')

            if table is not None and len(table):
                cache.save(table)
            else:
                cache.save_empty()

        table = cache.data

    if not table:
        return None

    table.rename_columns(table.colnames, [_.lower() for _ in table.colnames])

    return table[0]


def _plot_xp(xp, path, title, show=False):
    """The XP spectrum, in erg/s/cm2/A against nm."""
    lam = np.asarray(xp['wavelength'], dtype=float)
    flux = np.asarray(xp['flux'], dtype=float) * GAIA_XP_TO_CGS
    err = np.asarray(xp['flux_error'], dtype=float) * GAIA_XP_TO_CGS

    # The fluxes run to 1e-14 or so, which no axis should have to say
    scale = 1e-14

    with plots.figure_saver(path, figsize=(8, 4), show=show) as fig:
        ax = fig.add_subplot(1, 1, 1)

        ax.fill_between(lam, (flux - err)/scale, (flux + err)/scale,
                        alpha=0.25, color='#2980b9', lw=0)
        ax.plot(lam, flux/scale, '-', lw=1, color='#2980b9')

        ax.grid(alpha=0.2)
        ax.set_xlabel('Wavelength, nm')
        ax.set_ylabel(r'Flux, $10^{-14}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$')
        ax.set_title(title)


def _plot_rvs(rvs, path, title, show=False):
    """The RVS spectrum, relative to the continuum, against nm."""
    lam = np.asarray(rvs['wavelength'], dtype=float)
    flux = np.asarray(rvs['flux'], dtype=float)
    err = np.asarray(rvs['flux_error'], dtype=float)

    with plots.figure_saver(path, figsize=(8, 4), show=show) as fig:
        ax = fig.add_subplot(1, 1, 1)

        ax.fill_between(lam, flux - err, flux + err,
                        alpha=0.25, color='#c2185b', lw=0)
        ax.plot(lam, flux, '-', lw=0.8, color='#c2185b')

        # The three lines the window was chosen for, and which the radial
        # velocities are measured from
        for line in GAIA_RVS_CA_TRIPLET:
            ax.axvline(line, color='#7f8c8d', lw=0.6, ls='--', alpha=0.6)

        ax.grid(alpha=0.2)
        ax.set_xlabel('Wavelength, nm')
        ax.set_ylabel('Flux, relative to the continuum')
        ax.set_title(title + "  (dashed: Ca II triplet)")


def _xp_dr4(source4, basepath, log, refresh):
    """The DR4 XP spectrum, sampled from its coefficients, or None."""
    row = _cached_datalink(f"gaiadr4_xp_{source4}.vot", basepath, log,
                           'Gaia DR4 XP coefficients', refresh,
                           'MEAN_SPECTRUM_XP', source4, 'DR4')

    if row is None:
        log("The DataLink has no DR4 XP coefficients for this source")
        return None

    xp = _xp_sampled(row[0], source4, release='dr4')
    log("Sampled from the DR4 XP coefficients, with GaiaXPy's DR4 "
        "coefficient correction, every 2 nm")

    return xp


def _xp_dr3(config, ra, dec, basepath, log, refresh):
    """The DR3 XP spectrum: the sampled one where it was published, and
    otherwise the one its coefficients describe. None where there is none.

    Asked for only where the catalogue row says it exists. A target whose info
    step ran before the row was kept here has no word either way, and is asked.
    """
    published = config.get('gaia_dr3_xp')
    source = config.get('gaia_source')

    if published == 'none' or not source:
        return None

    with cached_votable_query(f"gaiaxp_{ra:.4f}_{dec:.4f}.vot", basepath, log,
                              'Gaia DR3 XP spectrum', refresh=refresh) as cache:
        if not cache.hit:
            xp = None
            # Whether every service asked answered, so that an empty answer
            # may be cached as one
            answered = True

            if published in ('sampled', None):
                try:
                    # Vizier serves the same spectra as the mission archive -
                    # checked point by point, and identical to the precision
                    # they are stored at
                    xp = cds.vizier_region(ra, dec, GAIA_XP_SR,
                                           GAIA_XP_CATALOGUE, log=log)

                    if xp is not None:
                        # A cone this size can hold more than one Gaia source,
                        # each with its own spectrum
                        if 'Source' in xp.colnames:
                            wanted = xp['Source'] == source
                            xp = xp[wanted] if np.sum(wanted) else None

                    if xp is not None:
                        xp = Table({
                            'wavelength': np.asarray(xp['lambda'], dtype=float),
                            'flux': np.asarray(xp['Flux'], dtype=float),
                            'flux_error': np.asarray(xp['e_Flux'], dtype=float),
                        })
                        xp.sort('wavelength')
                except Exception as e:
                    log(f"Error: could not fetch the sampled DR3 XP spectrum: {e}")
                    answered = False
                    xp = None

            if xp is None and published in ('continuous', 'sampled', None):
                try:
                    row = _xp_coefficients(source, log=log)

                    if row is not None:
                        xp = _xp_sampled(row, source)
                        log("Sampled from the DR3 XP coefficients, at the "
                            "wavelengths the archive samples its own spectra at")
                except Exception as e:
                    log(f"Error: could not get the DR3 XP spectrum from its coefficients: {e}")
                    answered = False
                    xp = None

            if xp is not None:
                cache.save(xp)
            elif answered:
                cache.save_empty()
            else:
                raise SourceError("could not get the Gaia DR3 XP spectrum")

        return cache.data


def _rvs_dr4(source4, basepath, log, refresh):
    """The DR4 mean RVS spectrum, or None."""
    rvs = _cached_datalink(f"gaiadr4_rvs_{source4}.vot", basepath, log,
                           'Gaia DR4 RVS spectrum', refresh,
                           'MEAN_SPECTRUM_RVS', source4, 'DR4')

    if rvs is None:
        log("The DataLink has no DR4 RVS spectrum for this source")
        return None

    out = Table({
        'wavelength': np.asarray(rvs['wavelength'], dtype=float),
        'flux': np.ma.filled(np.ma.asarray(rvs['flux'], dtype=float), np.nan),
        'flux_error': np.ma.filled(np.ma.asarray(rvs['flux_error'], dtype=float), np.nan),
    })
    out.sort('wavelength')

    return out


def _rvs_dr3(config, ra, dec, basepath, log, refresh):
    """The DR3 mean RVS spectrum, from Vizier, or None."""
    source = config.get('gaia_source')

    if config.get('gaia_dr3_rvs') is False or not source:
        return None

    with cached_votable_query(f"gaiarvs_{ra:.4f}_{dec:.4f}.vot", basepath, log,
                              'Gaia DR3 RVS spectrum', refresh=refresh) as cache:
        if not cache.hit:
            try:
                rvs = cds.vizier_region(ra, dec, GAIA_RVS_SR,
                                        GAIA_RVS_CATALOGUE, log=log)
            except Exception as e:
                raise SourceError(f"could not fetch the Gaia DR3 RVS spectrum: {e}")

            if rvs is not None and 'Source' in rvs.colnames:
                wanted = rvs['Source'] == source
                rvs = rvs[wanted] if np.sum(wanted) else None

            if rvs is not None:
                rvs = Table({
                    'wavelength': np.asarray(rvs['lambda'], dtype=float),
                    'flux': np.asarray(rvs['Flux'], dtype=float),
                    'flux_error': np.asarray(rvs['e_Flux'], dtype=float),
                    'transits': np.asarray(rvs['NTransit'], dtype=float),
                })
                rvs.sort('wavelength')
                cache.save(rvs)
            else:
                cache.save_empty()

        return cache.data


def _rvs_epochs_dr4(source4, basepath, log, refresh):
    """The DR4 RVS spectrum of every transit, as one long table, or None.

    Each transit's is on the mean spectrum's grid, divided by its own
    continuum, and tagged with the time it was taken - so that a line moving
    or changing shape between transits can be seen, which the mean averages
    away. Ordered by time.
    """
    import zipfile

    with cached_votable_query(f"gaiadr4_rvsepoch_{source4}.zip", basepath, log,
                              'Gaia DR4 epoch RVS spectra', refresh=refresh,
                              raw=True) as cache:
        if not cache.hit:
            content = _datalink('EPOCH_SPECTRUM_RVS', source4, 'DR4', log,
                                archive=True)
            if content:
                cache.save(content)
            else:
                cache.save_empty()

        content = cache.data

    if not content:
        return None

    pieces = []

    with zipfile.ZipFile(BytesIO(content)) as archive:
        for name in archive.namelist():
            from astropy.io.votable import parse_single_table

            votable = parse_single_table(BytesIO(archive.read(name)))
            params = {_.name: _.value for _ in votable.params}
            table = votable.to_table()

            if not len(table) or params.get('obs_time_rv') is None:
                continue

            pieces.append(Table({
                'mjd': np.full(len(table), float(params['obs_time_rv']) + GAIA_MJD0),
                'transit_id': np.full(len(table), int(params.get('transit_id', 0)),
                                      dtype=np.int64),
                'wavelength': np.asarray(table['wavelength'], dtype=float),
                'flux': np.ma.filled(np.ma.asarray(table['flux'], dtype=float), np.nan),
                'flux_error': np.ma.filled(np.ma.asarray(table['flux_error'], dtype=float), np.nan),
            }))

    if not pieces:
        return None

    from astropy.table import vstack

    out = vstack(pieces)
    out.sort(['mjd', 'wavelength'])

    return out


def _plot_rvs_epochs(epochs, path, title, show=False):
    """The transits' RVS spectra one above another, in the order taken.

    An image rather than a stack of curves: with a hundred transits a stack is
    a wall of ink, while here a line moving between them is a line that bends.
    The rows are evenly spaced, not by time, so that a run of transits a day
    apart is not squeezed into one row of pixels.
    """
    times = np.unique(np.asarray(epochs['mjd']))
    wave = np.unique(np.asarray(epochs['wavelength']))

    image = np.full((len(times), len(wave)), np.nan)
    row = np.searchsorted(times, epochs['mjd'])
    col = np.searchsorted(wave, epochs['wavelength'])
    image[row, col] = epochs['flux']

    with plots.figure_saver(path, figsize=(8, 4 + 0.03 * len(times)), show=show) as fig:
        ax = fig.add_subplot(1, 1, 1)

        im = ax.imshow(image, aspect='auto', origin='lower', cmap='gray',
                       vmin=np.nanpercentile(image, 1), vmax=min(np.nanpercentile(image, 99.5), 1.2),
                       extent=[wave[0], wave[-1], -0.5, len(times) - 0.5],
                       interpolation='nearest')
        fig.colorbar(im, ax=ax, label='Flux, relative to the continuum')

        for line in GAIA_RVS_CA_TRIPLET:
            ax.axvline(line, color='#c2185b', lw=0.6, ls='--', alpha=0.5)

        ticks = np.unique(np.linspace(0, len(times) - 1, min(len(times), 8)).astype(int))
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{times[_]:.0f}" for _ in ticks])

        ax.set_xlabel('Wavelength, nm')
        ax.set_ylabel('Transit, MJD')
        ax.set_title(title)


def _epphot_dr4(source4, basepath, log, refresh):
    """DR4 epoch photometry as one row per measurement, or None.

    Served one row per transit, each carrying its G, BP and RP at once, with
    times counted as DR3's are - barycentric TCB days from JD 2455197.5. The
    BP and RP measurements Gaia rejected as outliers are dropped, as DR3's
    were (see GAIA_EPPHOT_DR4_REJECTED); the log then says how many of the rest
    lie far from them, contamination by a neighbour and a genuine outburst
    looking alike from here.
    """
    table = _cached_datalink(f"gaiadr4_epphot_{source4}.vot", basepath, log,
                             'Gaia DR4 epoch photometry', refresh,
                             'EPOCH_PHOTOMETRY', source4, 'DR4')

    if table is None:
        log("The DataLink has no DR4 epoch photometry for this source")
        return None

    table.rename_columns(table.colnames, [_.lower() for _ in table.colnames])

    def column(name):
        return np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan)

    transit = np.asarray(table['transit_id'])
    ccd_flags = (np.array([np.asarray(_, dtype=int) for _ in table['phot_ccd_proc_flags']])
                 if 'phot_ccd_proc_flags' in table.colnames else None)
    mjd, mag, magerr, filt, transits = [], [], [], [], []

    for band, prefix in GAIA_EPPHOT_DR4_BANDS:
        t_ = column(f'{prefix}_obs_time')
        m_ = column(f'{prefix}_mag')
        f_ = column(f'{prefix}_flux')
        e_ = column(f'{prefix}_flux_error')

        idx = np.isfinite(t_) & np.isfinite(m_) & np.isfinite(f_) & (f_ > 0)

        rejected = np.zeros(len(table), dtype=bool)
        element = GAIA_EPPHOT_DR4_CCD.get(band)
        if ccd_flags is not None and element is not None and ccd_flags.shape[1] > element:
            rejected = (ccd_flags[:, element] & GAIA_EPPHOT_DR4_REJECTED) != 0
        nrejected = int(np.sum(idx & rejected))
        idx &= ~rejected

        # Far from the rest, by the scatter of the rest
        far = 0
        if np.sum(idx) > 5:
            median = np.median(m_[idx])
            mad = 1.4826 * np.median(np.abs(m_[idx] - median))
            if mad > 0:
                far = int(np.sum(np.abs(m_[idx] - median) > GAIA_EPPHOT_FAR * mad))

        log(f"{band}: {int(np.sum(idx)) + nrejected} epochs"
            + (f", {nrejected} rejected by Gaia as outliers" if nrejected else '')
            + (f", {far} of the rest more than {GAIA_EPPHOT_FAR:.0f} sigma from "
               "the median - kept" if far else ''))

        mjd.append(t_[idx] + GAIA_MJD0)
        mag.append(m_[idx])
        # Gaia quotes fluxes and their errors rather than magnitude errors
        magerr.append(2.5/np.log(10) * e_[idx]/f_[idx])
        filt.append(np.full(int(np.sum(idx)), band, dtype='<U2'))
        transits.append(transit[idx])

    return Table({
        'mjd': np.concatenate(mjd),
        'mag': np.concatenate(mag),
        'magerr': np.concatenate(magerr),
        'filter': np.concatenate(filt),
        'TransitID': np.concatenate(transits),
    })


def _epphot_dr3(ra, dec, basepath, log, refresh):
    """DR3 epoch photometry, from Vizier, as one row per measurement, or None.

    Published for the sources Gaia flags as variable, so most targets have none.
    """
    with cached_votable_query(f"gaiadr3_epphot_{ra:.4f}_{dec:.4f}.vot", basepath,
                              log, 'Gaia DR3 epoch photometry', refresh=refresh) as cache:
        if not cache.hit:
            try:
                epphot = cds.vizier_cat(ra, dec, GAIA_EPPHOT_SR, 'I/355/epphot',
                                        augment_bands=False, log=log)
            except Exception as e:
                raise SourceError("could not fetch the Gaia DR3 epoch photometry - "
                                  f"{type(e).__name__}: {e}")

            if epphot is not None:
                cache.save(epphot)
            else:
                cache.save_empty()

        epphot = cache.data

    if not epphot:
        return None

    # A cone of a few arcsec may still catch a neighbour, and mixing two
    # stars' transits would be worse than missing one
    sources = np.unique(epphot['Source'])
    if len(sources) > 1:
        dist = np.hypot((np.asarray(epphot['RA_ICRS'], float) - ra)
                        * np.cos(np.deg2rad(dec)),
                        np.asarray(epphot['DE_ICRS'], float) - dec)
        closest = epphot['Source'][np.argmin(dist)]
        log(f"{len(sources)} Gaia sources within {GAIA_EPPHOT_SR:.0f} arcsec, "
            f"keeping the closest one ({closest})")
        epphot = epphot[epphot['Source'] == closest]

    # Gaia gives one row per transit, carrying a time and a magnitude for each
    # band at once. Unpacked here into one row per measurement, the way every
    # other source is stored.
    mjd, mag, magerr, filt, transit = [], [], [], [], []

    for band, tcol, mcol, fcol, ecol, rcol in GAIA_EPPHOT_BANDS:
        t_ = np.asarray(epphot[tcol], float)
        m_ = np.asarray(epphot[mcol], float)
        f_ = np.asarray(epphot[fcol], float)
        e_ = np.asarray(epphot[ecol], float)
        rejected = np.asarray(epphot[rcol]).astype(int) != 0

        idx = np.isfinite(t_) & np.isfinite(m_) & np.isfinite(f_) & (f_ > 0)

        log(f"{band}: {int(np.sum(idx))} epochs"
            + (f", {int(np.sum(idx & rejected))} rejected by Gaia"
               if np.any(idx & rejected) else ''))

        idx &= ~rejected

        mjd.append(t_[idx] + GAIA_MJD0)
        mag.append(m_[idx])
        # Gaia quotes fluxes and their errors rather than magnitude errors
        magerr.append(2.5/np.log(10) * e_[idx]/f_[idx])
        filt.append(np.full(int(np.sum(idx)), band, dtype='<U2'))
        transit.append(np.asarray(epphot['TransitID'])[idx])

    return Table({
        'mjd': np.concatenate(mjd),
        'mag': np.concatenate(mag),
        'magerr': np.concatenate(magerr),
        'filter': np.concatenate(filt),
        'TransitID': np.concatenate(transit),
    })


def _write_epphot(gaia, release, config, basepath, log, show=False):
    """Write the epoch photometry out, with G moved onto g for the combined
    light curve, and plot it."""
    gaia.sort('mjd')

    log_conversion(
        log, f'Gaia {release}',
        'no conversion applied - each band is published as measured',
        {'colour term': ('none', 'G, BP and RP are already on the Gaia scale'),
         'magnitude error': '2.5/ln(10) * e_F/F, as Gaia quotes fluxes'},
        npoints=len(gaia),
        heading=False,
    )

    # G onto g for the combined light curve. G rather than BP, which sits
    # nearer g and would need the smaller correction: G is the better measured
    # of the two and its relation the better determined.
    bp_minus_rp, bp_minus_rp_origin = assumed_color(config, 'BP_minus_RP')

    gaia['mag_g'] = np.nan
    idx_G = gaia['filter'] == 'G'
    gaia['mag_g'][idx_G] = gaia_g_to_g(gaia['mag'][idx_G], bp_minus_rp)

    n_G = int(np.sum(idx_G))

    if n_G:
        lo, hi = GAIA_G_TO_G_RANGE
        if not lo <= bp_minus_rp <= hi:
            log(f"Warning: (BP - RP) = {bp_minus_rp:.3f} is outside "
                f"{lo} to {hi}, where the relation was fitted - the "
                f"converted g is an extrapolation")

        log_conversion(
            log, f'Gaia {release}',
            GAIA_G_TO_G_FORMULA,
            {'(BP - RP)': (bp_minus_rp, bp_minus_rp_origin),
             'scatter of the relation': GAIA_G_TO_G_SIGMA,
             'valid for': f"{lo} < BP - RP < {hi}"},
            npoints=n_G,
            note='Gaia EDR3 documentation, Table 5.6; the colour is '
                 'assumed constant and the native bands are kept',
            heading=False,
        )

    log_bands(log, f'Gaia {release}', [
        {'label': band, 'kind': 'native',
         'npoints': int(np.sum(gaia['filter'] == band)),
         'note': 'per-transit photometry, as reported'}
        for band, *_ in GAIA_EPPHOT_BANDS
    ] + [
        {'label': 'g (conv.)', 'kind': 'derived', 'npoints': n_G,
         'note': 'G on the common g scale'},
    ], heading=False)

    gaia.meta['release'] = f'Gaia {release}'
    gaia.write(os.path.join(basepath, 'gaia.vot'), format='votable', overwrite=True)
    gaia.write(os.path.join(basepath, 'gaia.txt'), format='ascii.commented_header', overwrite=True)
    log(f"Gaia {release} epoch photometry written to file:gaia.vot")
    log(f"Gaia {release} epoch photometry written to file:gaia.txt")

    _plot_epoch_photometry(
        gaia, GAIA_COLOURS, os.path.join(basepath, 'gaia.png'),
        f"{config['target_name']} - Gaia {release} epoch photometry",
        show=show)
    log("Gaia epoch photometry lightcurve written to file:gaia.png")


@survey_source(
    name='Gaia',
    short_name='Gaia',
    state_acquiring='acquiring Gaia data',
    state_acquired='Gaia data acquired',
    log_file='gaia.log',
    output_files=['gaia.log', 'gaia.vot', 'gaia.png',
                  'gaia_xp.png', 'gaia_xp.vot',
                  'gaia_rvs.png', 'gaia_rvs.vot',
                  'gaia_rvs_epochs.png', 'gaia_rvs_epochs.vot'],
    button_text='Get Gaia data',
    form_fields={
        'gaia_rvs_min_snr': {
            'type': 'float',
            'label': 'Minimum RVS signal to noise',
            'initial': GAIA_RVS_MIN_SNR,
            'required': False,
        },
    },
    help_text='Gaia DR4 (or DR3) XP and RVS spectra and epoch photometry',
    # Right after the info step, where it was a part of it until DR4
    order=2,
    about=(
        "Gaia - three-band photometry of every transit over the mission, and "
        "two mean spectra: the low-resolution BP/RP (XP) spectrum over the "
        "whole optical, and the RVS spectrum around the calcium triplet. From "
        "DR4 through the mission archive's DataLink, and from DR3 where DR4 "
        "has none. The catalogue values - parallax, proper motion and the "
        "astrophysical parameters - are the target info step's."),
    about_links=[
        ('Gaia DR4', 'https://www.cosmos.esa.int/web/gaia/dr4'),
        ('Gaia DR3', 'https://www.cosmos.esa.int/web/gaia/dr3'),
        ('Gaia archive', 'https://gea.esac.esa.int/archive/'),
        ('GaiaXPy', 'https://gaia-dpci.github.io/GaiaXPy-website/'),
    ],
    acknowledgement=(
        "This work presents results from the European Space Agency (ESA) "
        "space mission Gaia. Gaia data are being processed by the Gaia Data "
        "Processing and Analysis Consortium (DPAC). Funding for the DPAC is "
        "provided by national institutions, in particular the institutions "
        "participating in the Gaia MultiLateral Agreement (MLA). The Gaia "
        "mission website is https://www.cosmos.esa.int/gaia. The Gaia "
        "archive website is https://archives.esac.esa.int/gaia."),
    # Laid out with the photometry, as its light curve is drawn with the rest;
    # but a run after spectra wants its two spectra as much
    kind=KIND_PHOTOMETRY,
    extra_kinds=[KIND_SPECTROSCOPY],
    data_files=['gaia.vot', 'gaia_xp.vot', 'gaia_rvs.vot'],
    # Lightcurve metadata
    votable_file='gaia.vot',
    lc_bands=[
        surveys.band(band, 'mag', 'magerr', surveys.BAND_NATIVE,
                     filter_column='filter', filter_value=band, color=color,
                     note='Gaia per-transit photometry, as reported')
        for band, color in GAIA_COLOURS
    ] + [
        surveys.band('g (conv.)', 'mag_g', 'magerr', surveys.BAND_DERIVED,
                     filter_column='filter', filter_value='G', color='#7f7f7f',
                     note='G onto g through an assumed BP - RP '
                          '(Gaia EDR3 documentation, Table 5.6)',
                     combined=True),
    ],
    lc_mag_column='mag',
    lc_err_column='magerr',
    lc_filter_column='filter',
    lc_color='#333333',
    lc_mode='magnitude',
    lc_short=True,
    # Coloured last in the combined light curve, as when it was the info step's
    combined_order=999,
    # Spectral viewer. Two spectra of the one mission - the XP sampled
    # spectrum and the RVS mean spectrum - so they are matched by a glob and
    # named individually rather than sharing the one label.
    spectrum_files='gaia_*.txt',
    spectrum_label='Gaia',
    spectrum_labels={'xp': 'XP', 'rvs': 'RVS'},
    # By filename order, which is how the viewer enumerates them: gaia_rvs
    # before gaia_xp. Written in that order so that XP keeps the blue it has
    # always had rather than being recoloured by the arrival of a second
    # spectrum beside it.
    spectrum_palette=['#c2185b', '#2980b9'],
    template_layout='complex',
    main_plot='gaia.png',
    additional_plots=['gaia_xp.png', 'gaia_rvs.png', 'gaia_rvs_epochs.png'],
)
def target_gaia(config, basepath=None, verbose=True, show=False):
    """Acquire the Gaia spectra and epoch photometry of the target.

    DR4 first, through the DataLink, for the source the info step matched in
    DR4; DR3 for whatever DR4 has not got, or could not be got from it. A
    product that could be got from neither fails the step, once the others
    have been written - so that the step says the archive let it down rather
    than that the star has nothing.
    """
    log = _log_function(verbose)

    # Read, not consumed: a chain must refresh every step it runs, so the flag
    # is cleared once the whole run finishes rather than by the first source
    refresh_cache = bool(config.get('refresh_cache', False))

    cleanup_paths(get_output_files('gaia'), basepath=basepath)

    # Which release each product came from, as the last run found it
    for key in ('gaia_xp_release', 'gaia_rvs_release', 'gaia_epphot_release'):
        config.pop(key, None)

    ra = config.get('target_ra')
    dec = config.get('target_dec')

    if ra is None or dec is None:
        raise RuntimeError("Coordinates required for the Gaia query")

    source3 = config.get('gaia_source')
    source4 = config.get('gaia_dr4_source')

    if not source3 and not source4:
        log("No Gaia source was matched to the target by the info step")
        return

    log(f"Gaia DR4 source: {source4 or 'none'}")
    log(f"Gaia DR3 source: {source3 or 'none'}")

    # What could not be got, by product, for the step to fail on at the end
    failed = []

    status = None
    if source4:
        try:
            status = _dr4_status(source4, basepath, log, refresh_cache)
        except SourceError as e:
            log(f"Error: could not ask Gaia DR4 what it has for the source: {e}")

    # ---- XP

    log("\n---- XP spectrum ----\n")

    xp, release, errors = None, None, []

    if source4 and (status is None or _number(status, 'bp_n_transits') is not None):
        try:
            xp = _xp_dr4(source4, basepath, log, refresh_cache)
            release = 'DR4' if xp is not None else None
        except SourceError as e:
            errors.append(f"DR4: {e}")
            log(f"Error: could not get the DR4 XP spectrum: {e}")
    elif source4:
        log("Gaia DR4 published no XP spectrum for this source")

    if xp is None:
        try:
            xp = _xp_dr3(config, ra, dec, basepath, log, refresh_cache)
            release = 'DR3' if xp is not None else None
        except SourceError as e:
            errors.append(f"DR3: {e}")

    if xp is not None and len(xp):
        lam = np.asarray(xp['wavelength'], dtype=float)
        log(f"Gaia {release} XP spectrum: {len(xp)} points from "
            f"{lam.min():.0f} to {lam.max():.0f} nm")
        log("Sampled from the basis functions Gaia publishes rather than "
            "observed as drawn, at a resolution of some tens - the wiggles "
            "are mostly the reconstruction, not lines")

        _plot_xp(xp, os.path.join(basepath, 'gaia_xp.png'),
                 f"{config['target_name']} - Gaia {release} XP spectrum", show=show)
        log("XP spectrum plot saved to file:gaia_xp.png")

        write_spectrum(Table({
            'wavelength': lam * GAIA_XP_TO_ANGSTROM,
            'flux': np.asarray(xp['flux'], dtype=float) * GAIA_XP_TO_CGS,
            'flux_error': np.asarray(xp['flux_error'], dtype=float) * GAIA_XP_TO_CGS,
        }), basepath, 'gaia_xp')
        log("XP spectrum written to file:gaia_xp.vot")
        log("XP spectrum written to file:gaia_xp.txt")
        config['gaia_xp_release'] = release
    elif errors:
        failed.append('XP spectrum (' + '; '.join(errors) + ')')
    else:
        log("No XP spectrum was published for this source")

    # ---- RVS

    log("\n---- RVS spectrum ----\n")

    rvs, release, errors = None, None, []

    snr = _number(status, 'rvs_spec_sig_to_noise') if status is not None else None

    min_snr = config.get('gaia_rvs_min_snr')
    min_snr = GAIA_RVS_MIN_SNR if min_snr is None else float(min_snr)

    if source4 and status is not None and (snr is None or snr < min_snr):
        log("Gaia DR4 published no RVS spectrum for this source" if snr is None else
            f"Gaia DR4 RVS spectrum not fetched: its signal to noise is "
            f"{snr:.1f}, below the {min_snr:g} asked for")
    elif source4:
        try:
            rvs = _rvs_dr4(source4, basepath, log, refresh_cache)
            release = 'DR4' if rvs is not None else None
        except SourceError as e:
            errors.append(f"DR4: {e}")
            log(f"Error: could not get the DR4 RVS spectrum: {e}")

    # DR3's RVS spectra are a brighter subset of DR4's, so DR3 is asked only
    # where DR4 could not be: no DR4 source, or no answer from it
    if rvs is None and (not source4 or status is None or errors):
        try:
            rvs = _rvs_dr3(config, ra, dec, basepath, log, refresh_cache)
            release = 'DR3' if rvs is not None else None
        except SourceError as e:
            errors.append(f"DR3: {e}")

    if rvs is not None and len(rvs):
        lam = np.asarray(rvs['wavelength'], dtype=float)

        transits = (_number(rvs[0], 'transits')
                    if 'transits' in rvs.colnames else None)

        log(f"Gaia {release} RVS spectrum: {len(rvs)} points from "
            f"{lam.min():.1f} to {lam.max():.1f} nm"
            + (f", combined from {int(transits)} transits" if transits else '')
            + (f", signal to noise {snr:.0f}" if release == 'DR4' and snr else ''))
        log("Continuum normalised rather than flux calibrated, as the "
            "mission publishes it - the numbers run about one")

        _plot_rvs(rvs, os.path.join(basepath, 'gaia_rvs.png'),
                  f"{config['target_name']} - Gaia {release} RVS spectrum", show=show)
        log("RVS spectrum plot saved to file:gaia_rvs.png")

        write_spectrum(Table({
            'wavelength': lam * GAIA_RVS_TO_ANGSTROM,
            'flux': np.asarray(rvs['flux'], dtype=float),
            'flux_error': np.asarray(rvs['flux_error'], dtype=float),
        }), basepath, 'gaia_rvs', calibrated=False)
        log("RVS spectrum written to file:gaia_rvs.vot")
        log("RVS spectrum written to file:gaia_rvs.txt")
        config['gaia_rvs_release'] = release

        # The transits it was combined from. DR4's alone - DR3 published none
        # - and worth having rather than needed, so that not getting them is
        # said and does not fail the step.
        if release == 'DR4':
            try:
                epochs = _rvs_epochs_dr4(source4, basepath, log, refresh_cache)
            except SourceError as e:
                log(f"Warning: could not get the DR4 epoch RVS spectra: {e}")
                epochs = None

            if epochs is not None:
                ntransits = len(np.unique(epochs['mjd']))
                log(f"Gaia DR4 epoch RVS spectra: {ntransits} transits, from "
                    f"MJD {np.min(epochs['mjd']):.0f} to {np.max(epochs['mjd']):.0f}")

                epochs['wavelength'] *= GAIA_RVS_TO_ANGSTROM
                epochs['wavelength'].unit = 'Angstrom'
                epochs.write(os.path.join(basepath, 'gaia_rvs_epochs.vot'),
                             format='votable', overwrite=True)
                log("Epoch RVS spectra written to file:gaia_rvs_epochs.vot")

                epochs['wavelength'] /= GAIA_RVS_TO_ANGSTROM
                _plot_rvs_epochs(epochs, os.path.join(basepath, 'gaia_rvs_epochs.png'),
                                 f"{config['target_name']} - Gaia DR4 RVS spectrum "
                                 "of each transit  (dashed: Ca II triplet)", show=show)
                log("Epoch RVS spectra plotted in file:gaia_rvs_epochs.png")
            else:
                log("No DR4 epoch RVS spectra for this source")
    elif errors:
        failed.append('RVS spectrum (' + '; '.join(errors) + ')')
    elif not (source4 and status is not None and snr is not None):
        log("No RVS spectrum was published for this source")

    # ---- Epoch photometry

    log("\n---- Epoch photometry ----\n")

    gaia, release, errors = None, None, []

    epochs = [_number(status, f'phot_{_}_n_cal') or 0 for _ in ('g', 'bp', 'rp')] \
        if status is not None else None

    if source4 and epochs is not None and not any(epochs):
        log("Gaia DR4 published no epoch photometry for this source")
    elif source4:
        if epochs:
            log(f"Gaia DR4 has {int(epochs[0])} G, {int(epochs[1])} BP and "
                f"{int(epochs[2])} RP calibrated epochs")
        try:
            gaia = _epphot_dr4(source4, basepath, log, refresh_cache)
            release = 'DR4' if gaia is not None else None
        except SourceError as e:
            errors.append(f"DR4: {e}")
            log(f"Error: could not get the DR4 epoch photometry: {e}")

    if gaia is None:
        try:
            gaia = _epphot_dr3(ra, dec, basepath, log, refresh_cache)
            release = 'DR3' if gaia is not None else None
        except SourceError as e:
            errors.append(f"DR3: {e}")

    if gaia is not None and len(gaia):
        log(f"Gaia {release} epoch photometry: {len(gaia)} measurements")
        _write_epphot(gaia, release, config, basepath, log, show=show)
        config['gaia_epphot_release'] = release
    elif errors:
        failed.append('epoch photometry (' + '; '.join(errors) + ')')
    elif gaia is not None:
        log("Warning: No usable Gaia epoch photometry")
    else:
        log("No Gaia epoch photometry was published for this source")

    if failed:
        raise SourceError("could not get the Gaia " + ', '.join(failed))
