"""Target info acquisition module.

Resolves target coordinates and fetches catalog photometry from SIMBAD,
Gaia DR3 and DR4, Pan-STARRS DR2, and other catalogs.
"""

import os
import re
from collections import namedtuple
import numpy as np
import requests
from io import BytesIO

from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.time import Time

from astroquery.ipac.irsa.irsa_dust import IrsaDust

# STDPipe
from stdpipe import catalogs, resolve, plots

from ..surveys import survey_source, get_all_output_files, KIND_ALWAYS
from . import cds, references, vizier
from .utils import (cleanup_paths, cached_votable_query, write_spectrum,
                    log_bands, log_conversion, assumed_color, plot_with_errors,
                    r_to_g, R_TO_G_FORMULA,
                    gaia_g_to_g, GAIA_G_TO_G_FORMULA, GAIA_G_TO_G_RANGE,
                    GAIA_G_TO_G_SIGMA)


# Gaia timestamps are barycentric JD in TCB, counted from 2010-01-01
GAIA_MJD0 = 2455197.5 - 2400000.5

# Cone radius for the epoch photometry, in arcsec
GAIA_EPPHOT_SR = 5.0

# The sampled XP spectra, as Vizier serves them, and the radius to look in
GAIA_XP_CATALOGUE = 'I/355/xpsample'
GAIA_XP_SR = 5.0

# Vizier serves the XP spectra in W/nm/m2 against wavelengths in nm, where
# every spectrum here is written in erg/s/cm2/A against Angstrom. A watt is
# 1e7 erg/s, a square metre 1e4 cm2 and a nanometre 10 Angstrom, so the flux
# is a hundred times what the catalogue says.
GAIA_XP_TO_CGS = 100.0
GAIA_XP_TO_ANGSTROM = 10.0

# Where the sampled spectrum was not published - most sources, as it was for
# some 34 million of the 220 million with XP coefficients - it is sampled here
# from the coefficients, as the archive sampled its own. Two services hold
# them: the TAP service at AIP, which mirrors the release table, and the
# mission archive's DataLink. They agree value for value, and the spectrum
# sampled from them without truncation is the archive's sampled one to the
# float32 precision it is stored at.
GAIA_XP_COEFFICIENT_SERVERS = ['https://gaia.aip.de/tap/sync',
                               'https://gea.esac.esa.int/data-server/data']
GAIA_XP_TIMEOUT = (10, 60)

# The wavelengths, in nm, the archive's sampled spectra are given at
GAIA_XP_SAMPLING = np.arange(336, 1021, 2)

# The RVS mean spectra, as Vizier serves them, and the radius to look in.
#
# Gaia's third instrument, a narrow window around the calcium triplet that the
# radial velocities are measured from. It complements the XP spectra above
# rather than repeating them: those cover the whole optical at a resolving
# power of a few tens, which is a colour rather than a spectrum, where this
# covers 24 nm at eleven and a half thousand, and lines are lines.
#
# Published for about a million of the brightest stars, against 220 million
# with an XP spectrum, which is why both are asked for only when the
# catalogue row says they exist.
GAIA_RVS_CATALOGUE = 'I/355/rvsmean'
GAIA_RVS_SR = 5.0

# Nanometres as Vizier serves them, into the Angstrom every spectrum here is
# written in. The flux is not converted at all: the mission publishes these
# divided by their own continuum, so there is no flux scale to put them on.
GAIA_RVS_TO_ANGSTROM = 10.0

# The calcium triplet, in nm, which is why the window is where it is
GAIA_RVS_CA_TRIPLET = (849.8, 854.2, 866.2)

# AAVSO VSX, the variable star index, and the radius to look in. Wider than the
# cones above: many VSX positions come from surveys with coarse astrometry, or
# from discovery papers a century old.
VSX_CATALOGUE = 'B/vsx/vsx'
VSX_SR = 10.0

# What VSX means by its variability flag
VSX_FLAGS = {
    0: 'variable',
    1: 'suspected variable',
    2: 'constant or non-existing',
    3: 'misidentification or duplicate',
    4: 'not found',
}

# HJD to MJD, the epochs being quoted the old way
JD_TO_MJD = 2400000.5

# Bands worth tabulating the extinction in: the ones the sources here actually
# measure. IRSA offers twenty-five, most of them for instruments we never see.
DUST_FILTERS = [
    'CTIO U', 'CTIO B', 'CTIO V', 'CTIO R', 'CTIO I',
    'SDSS u', 'SDSS g', 'SDSS r', 'SDSS i', 'SDSS z',
    '2MASS J', '2MASS H', '2MASS Ks',
    'WISE-1', 'WISE-2',
]

# Astronomical unit in km divided by the Julian year in seconds: turns a proper
# motion in arcsec per year at a distance in parsecs into km/s
PM_TO_KMS = 4.740470446

# Gaia DR4, not on VizieR yet, so asked of the mission archive's TAP service,
# and of the mirror at AIP where the archive does not answer. The cone is
# searched by the archive's own index and the astrophysical parameters asked
# for separately by source_id: the two joined in one query run past the
# archive's time limit.
GAIA_DR4_TAP_SERVERS = ['https://gea.esac.esa.int/tap-server/tap/sync',
                        'https://gaia.aip.de/tap/sync']
GAIA_DR4_TIMEOUT = (10, 120)
GAIA_DR4_SR = 5.0

# DR4 positions are at J2017.5 where the target's are at J2000, so the match
# is made at J2000, each source carried back by its own proper motion. The
# cone it is searched in must be wide enough to hold the star at J2017.5:
# GAIA_DR4_CONE covers anything moving up to three arcsec a year, and a star
# DR3 says moves faster widens it further.
GAIA_DR4_EPOCH = 2017.5
GAIA_DR4_CONE = 60.0

GAIA_DR4_COLUMNS = [
    'source_id', 'ra', 'dec', 'ref_epoch', 'parallax', 'parallax_error',
    'pmra', 'pmra_error', 'pmdec', 'pmdec_error', 'ruwe',
    'phot_g_mean_mag', 'phot_g_mean_flux_over_error',
    'phot_bp_mean_mag', 'phot_bp_mean_flux_over_error',
    'phot_rp_mean_mag', 'phot_rp_mean_flux_over_error', 'bp_rp',
    'radial_velocity', 'radial_velocity_error', 'vbroad',
    'phot_variable_flag', 'phot_variable_best_class',
]

# The modules' answers, by the config key the DR3 sections keep them under -
# so that DR4 takes their place wherever it has one, and DR3 stands where it
# has not. GSP-Spec is taken calibrated, which DR4 publishes and DR3 did not.
GAIA_DR4_PARAMS = [
    ('x', 'teff_gspphot', 'gaia_teff', 'GSP-Phot Teff', '%.0f', ' K'),
    ('x', 'logg_gspphot', 'gaia_logg', 'GSP-Phot log g', '%.2f', ''),
    ('x', 'mh_gspphot', 'gaia_feh', 'GSP-Phot [M/H]', '%+.2f', ''),
    ('x', 'azero_gspphot', 'gaia_A0', 'GSP-Phot A0 (551 nm)', '%.3f', ' mag'),
    ('x', 'ag_gspphot', 'gaia_AG', 'GSP-Phot A(G)', '%.3f', ' mag'),
    ('h', 'teff_esphs', 'gaia_teff_esphs', 'ESP-HS Teff', '%.0f', ' K'),
    ('h', 'logg_esphs', 'gaia_logg_esphs', 'ESP-HS log g', '%.2f', ''),
    ('h', 'azero_esphs', 'gaia_a0_esphs', 'ESP-HS A0', '%.3f', ' mag'),
    ('h', 'vsini_esphs', 'gaia_vsini', 'ESP-HS v sin i', '%.0f', ' km/s'),
    ('r', 'teff_gspspec_calib', 'gaia_teff_gspspec', 'GSP-Spec Teff', '%.0f', ' K'),
    ('r', 'logg_gspspec_calib', 'gaia_logg_gspspec', 'GSP-Spec log g', '%.2f', ''),
    ('r', 'mh_gspspec_calib', 'gaia_feh_gspspec', 'GSP-Spec [M/H]', '%+.2f', ''),
    ('x', 'teff_espucd', 'gaia_teff_ucd', 'ESP-UCD Teff', '%.0f', ' K'),
    ('x', 'age_flame', 'gaia_age', 'FLAME age', '%.2f', ' Gyr'),
]

# The band the extinction law is anchored at when Gaia's A0 is scaled onto the
# others. A0 is monochromatic at 541.4 nm, which is V to well within the
# accuracy of any of this.
DUST_ANCHOR = 'CTIO V'

# The three-dimensional map of Edenhofer et al. (2023) reports extinction in the
# unit E of Zhang, Green & Rix (2023), whose curve gives A(V) = 2.8 E; dividing
# that by the usual R(V) puts it back on the E(B-V) the two-dimensional maps
# above are quoted in.
EDENHOFER_TO_AV = 2.8
EDENHOFER_RV = 3.1

# Bayestar2019 (Green et al. 2019) reports reddening in a unit of its own,
# normalised so that E(g-r) = 0.901 mag when E = 1 - which is the colour excess
# Schlafly & Finkbeiner (2011) give for E(B-V) = 1 of the map the two above are
# quoted in. Its unit is therefore that E(B-V), and the same law's A(V)/E(B-V)
# turns it into extinction.
BAYESTAR_TO_AV = 2.742
BAYESTAR_RV = 3.1

# How many rows of its pixel index to hold at a time while looking for the one
# a line of sight falls in. Twenty megabytes a slice, against the hundred and
# seventy the whole index is - several sources may be reading at once.
BAYESTAR_INDEX_CHUNK = 500000

# How many distances the profiles through the maps are drawn at
EDENHOFER_POINTS = 256

# Per band: name, and the columns holding its time, magnitude, flux, flux error
# and the flag raised when the variability analysis rejected the measurement
GAIA_EPPHOT_BANDS = [
    ('G',  'TimeG',  'Gmag',  'FG',  'e_FG',  'GrVFlag'),
    ('BP', 'TimeBP', 'BPmag', 'FBP', 'e_FBP', 'BPrVFlag'),
    ('RP', 'TimeRP', 'RPmag', 'FRP', 'e_FRP', 'RPrVFlag'),
]

# What each band of the two epoch photometries is drawn in. Read both by the
# plots below and by the registry entries at the foot of this module, so that
# a band is the same colour wherever it is looked at.
PS1_COLOURS = [('g', '#2ca02c'), ('r', '#d62728'), ('i', '#9467bd'),
               ('z', '#8c564b'), ('y', '#7f7f7f')]
GAIA_COLOURS = [('G', '#333333'), ('BP', '#1f77b4'), ('RP', '#d62728')]

# How much of the PSF has to fall on unmasked pixels before the flux fitted to
# it means anything. A star brighter than Pan-STARRS saturates at has its core
# masked away, and what is then fitted to the wings that survive scatters by
# whole magnitudes while still being quoted to a thousandth of one - so this
# takes out measurements that would otherwise arrive as the most precise on the
# plot and be believed.
PS1_QF_PERFECT = 0.95

# Where Pan-STARRS saturates, near enough, for the log to say why a bright star
# has nothing left after that cut
PS1_SATURATION_MAG = 13.5


def _plot_epoch_photometry(table, colours, path, title, show=False):
    """A look at the epoch photometry this step picked up along the way.

    Diagnostic rather than a data product. Pan-STARRS and Gaia both publish a
    light curve for a star this step is only asking about its brightness, and
    until now the only sign of what those held was a count of points in the
    log - a run of measurements that never varied and one with a night's
    outburst in it read exactly alike. The two are still not surveys of their
    own, so this is one small panel each rather than a section.

    Each band as measured, in the colour the viewer draws it in; the converted
    bands are left out, having nothing to say about the data that was fetched.
    """
    with plots.figure_saver(path, figsize=(8, 4), show=show) as fig:
        ax = fig.add_subplot(1, 1, 1)

        time = Time(np.asarray(table['mjd'], dtype=float), format='mjd').datetime
        band = np.asarray(table['filter'])

        for name, colour in colours:
            idx = band == name

            if not np.sum(idx):
                continue

            plot_with_errors(ax, time[idx], table['mag'][idx],
                             table['magerr'][idx], color=colour,
                             label=f"{name}")

        ax.invert_yaxis()
        ax.grid(alpha=0.2)
        ax.legend()

        ax.set_ylabel('Magnitude')
        ax.set_xlabel('Time')
        ax.set_title(title)


def _names(row):
    """The column names of a row, whether it is a table Row or a dict."""
    return row.colnames if hasattr(row, 'colnames') else list(row)


def _resolve(row, key):
    """The name this row actually spells a column with, or None.

    VizieR names some columns with brackets and slashes - [Fe/H], [alpha/Fe]-S
    - and those survive a live query intact but are rewritten when the reply is
    saved as a VOTable and read back again, [Fe/H] arriving as __Fe_H_. A name
    that worked on the first run then finds nothing on every run after it,
    silently, which is worse than failing. So the letters and digits are
    compared and the punctuation ignored - keeping the case, since b_ and B_
    are the lower and upper bound of the same quantity and must not collide.
    """
    names = _names(row)
    if key in names:
        return key

    wanted = re.sub(r'[^0-9A-Za-z]', '', key)
    for name in names:
        if re.sub(r'[^0-9A-Za-z]', '', str(name)) == wanted:
            return name

    return None


def _has(row, key):
    """Whether a row - a dict or a table row - carries a column at all.

    A table Row defines no membership test of its own, so `in` would fall back
    to iterating its values and compare the name against each of them.
    """
    return _resolve(row, key) is not None


def _number(row, key):
    """A column as a float, or None where Vizier has nothing to give.

    A missing cell arrives masked rather than absent or NaN, so it answers to
    neither of the usual tests.
    """
    name = _resolve(row, key)
    if name is None:
        return None

    value = row[name]

    if value is None or value is np.ma.masked:
        return None

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    return value if np.isfinite(value) else None


def _text(row, key):
    """A column as a stripped string, blank where Vizier has nothing to give."""
    if not _has(row, key):
        return ''

    value = row[key]

    if value is None or value is np.ma.masked:
        return ''

    return str(value).strip()


def _vsx_magnitude(row, key):
    """A VSX magnitude with everything it is qualified by.

    Each of them carries a limit flag when the star was only seen to be
    brighter or fainter than that, a colon when the value itself is uncertain,
    and the passband it was measured in - which is as often unfiltered or
    photographic as it is a standard one.
    """
    value = _number(row, key)

    if value is None:
        return None

    text = f"{_text(row, 'l_' + key)}{value:.2f}{_text(row, 'u_' + key)}"
    band = _text(row, 'n_' + key)

    return f"{text} {band}" if band else text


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


def _gaia_dr4_query(query, what, log=None, key=None):
    """The table a Gaia DR4 ADQL query returns, from the first server of
    GAIA_DR4_TAP_SERVERS to answer it."""
    def call(server):
        res = requests.post(server, timeout=GAIA_DR4_TIMEOUT, data={
            'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'votable',
            'QUERY': query})
        res.raise_for_status()

        # A refused or timed out query is a VOTable too, which would read as
        # no rows; and a server down for maintenance may answer with a page
        # of HTML, which is not an answer either
        if b'QUERY_STATUS" value="ERROR"' in res.content:
            raise cds.Refused("the query was refused")
        if b'<VOTABLE' not in res.content[:2000]:
            raise cds.Refused("the reply is not a VOTable")

        return Table.read(BytesIO(res.content), format='votable')

    return cds.ask(GAIA_DR4_TAP_SERVERS, call, what, log=log, key=key)


def _xp_sampled(row, source_id):
    """The spectrum the XP coefficients describe, at the archive's sampling.

    Without truncation, which the archive's sampled spectra did not use either:
    the higher-order coefficients carry little signal, but leaving them out
    gives a different spectrum from the published one.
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
        if name in ('source_id', 'datalinkID'):
            continue

        value = row[name]
        if np.ndim(value):
            value = np.ma.filled(np.ma.asarray(value, dtype=float), np.nan)
        record[name] = value

    # GaiaXPy reports its progress on the console, which here is a worker's log
    with open(os.devnull, 'w') as null, \
            contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
        spectra, sampling = calibrate(pd.DataFrame([record]),
                                      sampling=GAIA_XP_SAMPLING,
                                      truncation=False, save_file=False)

    return Table({
        'wavelength': np.asarray(sampling, dtype=float),
        'flux': np.asarray(spectra['flux'].iloc[0], dtype=float),
        'flux_error': np.asarray(spectra['flux_error'].iloc[0], dtype=float),
    })


# The three-dimensional maps are read one line of sight at a time, straight out
# of the files dustmaps downloaded, rather than through its query classes.
#
# Those classes hold the whole sky: Edenhofer materialises its 516 shells to
# 1.7 GB, Bayestar its best-fit profiles to 2.4 GB, and a worker that had met
# one distant target carried both for the rest of its life. A target is one
# line of sight, which is four healpix columns of one and a single row of the
# other, so nothing here needs the sky. What it costs instead is knowing how
# the two files are laid out, which is why each reader says what it is doing.


def dust_map_path(*parts):
    """A file under whatever directory dustmaps was configured to fetch into.

    Raises ImportError where dustmaps is not installed, which is how a missing
    map is told apart from a broken one.
    """
    from dustmaps.std_paths import data_dir

    return os.path.join(data_dir(), *parts)


# A three-dimensional map read along one line of sight: what it is called, the
# distances in parsecs it is defined between, the R(V) its A(V) is turned back
# into E(B-V) with, the colour it is drawn in, and A(V) accumulated out to a
# distance or an array of them
Dust3D = namedtuple('Dust3D', ['label', 'inner', 'outer', 'rv', 'colour',
                               'extinction_at'])


def _scalar_like(result, distance):
    """The profile as a number where one distance was asked about."""
    return result if np.ndim(distance) else float(result[0])


def edenhofer_profile(l, b):
    """The Edenhofer et al. (2023) map along one line of sight.

    Resolved into 516 shells over the nearest 1.25 kpc, so it is the one to
    read wherever it reaches; beyond that it has nothing to say at all.

    The file holds extinction density per shell over the whole sky. Its query
    interpolates over the four healpix pixels around the direction asked for,
    and in the log of the density accumulated outwards, so those four columns
    are read and accumulated here - the same arithmetic the map's own reader
    does to all 786432 of them.
    """
    from astropy.io import fits
    from dustmaps.edenhofer2023 import DATA_DIR_SUBDIR
    from healpy.pixelfunc import get_interp_weights

    path = dust_map_path(DATA_DIR_SUBDIR, 'mean_and_std_healpix.fits')

    with fits.open(path, memmap=True) as hdul:
        mean = hdul['MEAN']

        # The density within the innermost radius, which the map does not
        # resolve and reports as one number per direction
        inner_hdu = next(hdu for hdu in hdul
                         if hdu.name.lower().startswith('mean of integrated inner'))

        radii = np.asarray(hdul['RADIAL PIXEL CENTERS']
                           .data['radial pixel centers'], dtype=float)
        bounds = np.asarray(hdul['RADIAL PIXEL BOUNDARIES']
                            .data['radial pixel boundaries'], dtype=float)

        index, weight = get_interp_weights(mean.header['NSIDE'], l, b,
                                           nest=True, lonlat=True)
        index, weight = np.ravel(index), np.ravel(weight)

        # Density by shell volume, plus the unresolved sphere in the middle,
        # accumulated outwards and kept in the log the interpolation is done in
        column = np.array(mean.data[:, index], dtype=float)
        column *= np.diff(bounds)[:, np.newaxis]
        column[0] += inner_hdu.data[index]
        np.cumsum(column, axis=0, out=column)
        np.log(column, out=column)

    # The map is a set of shells, and the interpolation needs a point between
    # two of their centres, so its own bounds are just inside
    inner = radii[0] * 1.001
    outer = radii[-1] * 0.999

    def extinction_at(distance):
        d = np.clip(np.atleast_1d(distance).astype(float), inner, outer)

        # Between which pair of shells, and how far between them
        upper = np.searchsorted(radii, d)
        lower = upper - 1
        w = np.abs(np.stack((radii[upper] - d, radii[lower] - d)))
        w /= w.sum(axis=0)

        # (2 shells, 4 pixels, distances), summed over both
        value = column[np.stack((lower, upper))[:, :, np.newaxis],
                       np.arange(index.size)[np.newaxis, np.newaxis, :]]
        value = (value * weight).sum(axis=-1)
        value = (value * w).sum(axis=0)

        return _scalar_like(EDENHOFER_TO_AV * np.exp(value), distance)

    return Dust3D('Edenhofer et al. (2023)', inner, outer, EDENHOFER_RV,
                  '#8e44ad', extinction_at)


def bayestar_profile(l, b):
    """Bayestar2019 along one line of sight.

    Coarser than the map above and starting no nearer, but it runs to 60 kpc
    rather than 1.25, which is what makes it the fallback for a distant star.
    It is built out of Pan-STARRS photometry and so covers only the three
    quarters of the sky that survey saw, and says nothing at all south of
    dec = -30.

    The map is adaptive: each direction is a pixel at whichever of five healpix
    resolutions the stars there could constrain, listed in an index of four
    million rows that has to be searched to find the row a direction falls in.
    The index is the only bulky thing either map asks for, so it is walked a
    slice at a time and not kept - what comes out of it is one row of 120
    numbers, the maximum probability extinction profile, which is what the
    map's own 'best' mode returns.
    """
    import h5py
    from healpy.pixelfunc import ang2pix

    path = dust_map_path('bayestar', 'bayestar2019.h5')

    with h5py.File(path, 'r') as f:
        pixels = f['/pixel_info']
        edges = np.asarray(pixels.attrs['DM_bin_edges'], dtype=float)

        row = -1

        for start in range(0, pixels.shape[0], BAYESTAR_INDEX_CHUNK):
            block = pixels[start:start + BAYESTAR_INDEX_CHUNK]

            # A slice spans one resolution or two, and the pixel a direction
            # falls in is a different one at each of them
            for level in np.unique(block['nside']):
                found = np.flatnonzero(
                    (block['nside'] == level) &
                    (block['healpix_index'] == ang2pix(int(level), l, b,
                                                       nest=True, lonlat=True)))

                if found.size:
                    row = start + int(found[0])
                    break

            if row >= 0:
                break

        # Everywhere the survey looked is in the index exactly once; a
        # direction missing from it is one the map was never built for
        best = (np.asarray(f['/best_fit'][row], dtype=float)
                if row >= 0 else None)

    # Distance moduli, which is what the map is binned in
    inner = 10**(0.2*edges[0] + 1) * 1.001
    outer = 10**(0.2*edges[-1] + 1) * 0.999

    def extinction_at(distance):
        d = np.clip(np.atleast_1d(distance).astype(float), inner, outer)

        if best is None:
            return _scalar_like(np.full(d.shape, np.nan), distance)

        dm = 5*np.log10(d) - 5
        upper = np.searchsorted(edges, dm)

        # Clipped above, so every distance falls between two bins
        hi, lo = edges[upper], edges[upper - 1]
        a = (hi - dm) / (hi - lo)
        value = (1 - a)*best[upper] + a*best[upper - 1]

        return _scalar_like(BAYESTAR_TO_AV * value, distance)

    return Dust3D('Bayestar2019 (Green et al. 2019)', inner, outer,
                  BAYESTAR_RV, '#2980b9', extinction_at)


# The maps above in the order they are tried, each with the module whose
# fetch() downloads its data, for the message where it has not been
DUST_3D_MAPS = [
    ('Edenhofer et al. (2023)', 'dustmaps.edenhofer2023', edenhofer_profile),
    ('Bayestar2019', 'dustmaps.bayestar', bayestar_profile),
]


@survey_source(
    name='Target Info',
    short_name='Info',
    state_acquiring='acquiring info',
    state_acquired='info acquired',
    log_file='info.log',
    output_files=['info.log', 'galaxy_map.png', 'dust_3d.png', 'ps1.vot',
                  'ps1.txt', 'ps1.png', 'gaia.vot', 'gaia.txt', 'gaia.png',
                  'gaia_xp.png', 'gaia_xp.vot', 'gaia_xp.txt',
                  'gaia_rvs.png', 'gaia_rvs.vot', 'gaia_rvs.txt',
                  'references.vot', 'catalogues.vot'],
    button_text='Get Target Info',
    button_class='btn-info',
    # Coordinates every source queries by, and the colours they convert with
    provides_config=['target_ra', 'target_dec', 'B_minus_V', 'g_minus_r',
                     'BP_minus_RP'],
    # It begins by deleting every source's output files
    clears_other_sources=True,
    help_text='Resolve target coordinates and fetch catalog photometry',
    order=1,
    about=(
        "Not an archive of its own but the step that asks several: SIMBAD "
        "for what the target is called and where it is, the AAVSO VSX for "
        "whether it is a known variable and of what kind, VizieR for "
        "catalogue photometry, Gaia DR4 for parallax, proper motion and the "
        "astrophysical parameters, and Gaia DR3 for whatever DR4 lacks and "
        "for the XP and RVS spectra."),
    about_links=[
        ('SIMBAD', 'https://simbad.cds.unistra.fr/simbad/'),
        ('AAVSO VSX', 'https://vsx.aavso.org/'),
        ('VizieR', 'https://vizier.cds.unistra.fr/'),
        ('Gaia archive', 'https://gea.esac.esa.int/archive/'),
    ],
    # Not a source itself - it resolves what every source queries by
    kind=KIND_ALWAYS,
    # It resolves the target and describes it, which it can always do; the
    # photometry and the spectrum below are what it finds along the way
    data_files=[],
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
    # Template metadata
    template_layout='custom',
)
def target_info(config, basepath=None, verbose=True, show=False):
    """
    Acquire basic info on the target.

    Parameters
    ----------
    config : dict
        Configuration dictionary with target_name
    basepath : str, optional
        Base path for output files
    verbose : bool or callable, optional
        Verbose logging mode or log function
    show : bool, optional
        Show plots interactively
    """
    # Simple wrapper around print for logging in verbose mode only
    log = (verbose if callable(verbose) else print) if verbose else lambda *args,**kwargs: None

    # Read, not consumed: a chain must refresh every step it runs, so the flag
    # is cleared once the whole run finishes rather than by the first source
    refresh_cache = bool(config.get('refresh_cache', False))

    # Cleanup stale plots
    cleanup_paths(get_all_output_files(), basepath=basepath)

    # And what an earlier run said about the star, which is written below only
    # where something is found - so that a catalogue with nothing at the
    # position, or a target renamed to another star, does not leave the last
    # one's VSX type or Gaia parameters standing. Not the (B - V) and (g - r),
    # which the info form takes by hand, and which this step never overwrites.
    for key in list(config):
        if (key.startswith(('vsx_', 'gaia_', 'ebv_'))
            or key in ('BP_minus_RP', 'av_3d', 'dust_3d_map')):
            config.pop(key)

    log(f"Acquiring the info on {config['target_name']}")

    # Resolve. Cached, as the name resolvers are the one service every step of
    # every target depends on, and are down often enough to fail a run that
    # needs nothing else from them. A failure is never cached - it is not an
    # answer about the name.
    safe_name = re.sub(r'[^\w\-.]', '_', config['target_name'])

    with cached_votable_query(f"resolve_{safe_name}.vot", basepath, log,
                              'name resolver', refresh=refresh_cache) as cache:
        if not cache.hit:
            target = cds.resolve(config['target_name'], log=log)

            if target is not None:
                cache.save(Table({'ra': [target.ra.deg], 'dec': [target.dec.deg]}))
        elif cache.data is not None:
            target = SkyCoord(cache.data['ra'][0], cache.data['dec'][0], unit='deg')
        else:
            target = None

    try:
        config['target_ra'] = target.ra.deg
        config['target_dec'] = target.dec.deg

        log(f"Resolved to RA={config['target_ra']:.4f} Dec={config['target_dec']:.4f}")
    except:
        raise RuntimeError("Target not resolved")

    config['target_l'] = target.galactic.l.deg
    config['target_b'] = target.galactic.b.deg

    # Galactic coordinates
    log(f"Galactic l={target.galactic.l.deg:.4f} b={target.galactic.b.deg:.4f}")

    log("\n---- SIMBAD ----\n")

    cache_name = f"simbad_{safe_name}.vot"

    with cached_votable_query(cache_name, basepath, log, 'SIMBAD', refresh=refresh_cache) as cache:
        if not cache.hit:
            # Query SIMBAD - only if not cached. Nothing else in the step
            # depends on it, so a failure is reported and passed
            try:
                res = cds.simbad_region(
                    target, 5*u.arcsec, log=log,
                    fields=('otype', 'otypes', 'alltypes', 'ids', 'distance', 'sptype'))

                if res is not None:
                    cache.save(res)
                else:
                    cache.save_empty()
            except Exception as e:
                log(f"Error: could not query SIMBAD: {e}")
                res = None
        else:
            res = cache.data

    if not res or not len(res):
        log("No SIMBAD objects within 5 arcsec")
    else:
        for r in res:
            # TODO: select closest object?..
            log(f"{r['main_id']} = {r['otype']}") #
            log(f"{r['alltypes.otypes']}")

            if r['sp_type']:
                log(f"SpType = {r['sp_type']}")

            # Every catalogue that has the object, which tells where else to
            # look for it. SIMBAD pads the numbers into columns - 'BD+82    50'
            # - which reads oddly in a list and resolves just as well without
            if 'ids' in r.colnames and r['ids']:
                ids = [' '.join(_.split()) for _ in str(r['ids']).split('|')]
                log(f"\nIdentifiers ({len(ids)}): " + ", ".join(ids))

            # The papers about it, for the list on the target page. Nothing
            # else here depends on them, so a failure is reported and passed
            try:
                references.acquire(str(r['main_id']), safe_name, basepath, log,
                                   refresh=refresh_cache)
            except Exception as e:
                log(f"Error: could not list the references: {e}")
            # if r['Distance_distance']:
            #     log(f"Dist = {r['Distance_distance']:.2f} +{r['Distance_perr']:.2f} -{-r['Distance_merr']:.2f} {r['Distance_unit']}")

            break

    # Every catalogue with an entry at the position, read after the references
    # so as to put those from the papers about the target first. Nothing else
    # depends on it either.
    log("\n---- VizieR catalogues ----\n")

    try:
        vizier.acquire(config['target_ra'], config['target_dec'], basepath, log,
                       refresh=refresh_cache)
    except Exception as e:
        log(f"Error: could not list the catalogues: {e}")

    # AAVSO VSX, where a variable star is described by whoever has looked at it
    # most recently - so this is the place its period and type come from, if
    # anyone has ever published either
    log("\n---- AAVSO VSX ----\n")

    ra = config.get('target_ra')
    dec = config.get('target_dec')
    cache_name = f"vsx_{ra:.4f}_{dec:.4f}.vot"

    with cached_votable_query(cache_name, basepath, log, 'AAVSO VSX',
                              refresh=refresh_cache) as cache:
        if not cache.hit:
            try:
                vsx = cds.vizier_region(ra, dec, VSX_SR, VSX_CATALOGUE, log=log)

                if vsx is not None:
                    cache.save(vsx)
                else:
                    cache.save_empty()
                    vsx = None
            except Exception as e:
                log(f"Error: could not reach VizieR: {e}")
                vsx = None
        else:
            vsx = cache.data

    if vsx is not None and len(vsx):
        # Vizier's own _r is in the units the radius was given in, so the
        # separations are measured here rather than read off
        sep = SkyCoord(ra, dec, unit='deg').separation(
            SkyCoord(np.asarray(vsx['RAJ2000'], dtype=float),
                     np.asarray(vsx['DEJ2000'], dtype=float),
                     unit='deg')).arcsec
        vsx = vsx[np.argsort(sep)]
        sep = np.sort(sep)

        if len(vsx) > 1:
            log(f"{len(vsx)} entries within {VSX_SR:.0f} arcsec, nearest first")

        for i, row in enumerate(vsx):
            # A zero flag is the ordinary case - a variable star, which is what
            # the catalogue is made of - so only the rest is worth saying
            flag = _number(row, 'V')
            flag = VSX_FLAGS.get(int(flag)) if flag else None

            log(f"{_text(row, 'Name') or '(unnamed)'} at {sep[i]:.1f} arcsec"
                + (f" - {flag}" if flag else ""))

            vtype = _text(row, 'Type')
            if vtype:
                log(f"  Type = {vtype}")

            bright = _vsx_magnitude(row, 'max')
            faint = _vsx_magnitude(row, 'min')

            if bright and faint:
                # The second column holds an amplitude rather than a magnitude
                # whenever this flag is raised, which is how VSX records the
                # stars whose faint state nobody has measured
                if _text(row, 'f_min') == 'Y':
                    log(f"  Brightness = {bright}, amplitude {faint}")
                else:
                    log(f"  Brightness = {bright} ... {faint}")
            elif bright:
                log(f"  Brightness = {bright}")

            period = _number(row, 'Period')
            if period is not None:
                log(f"  Period = {_text(row, 'l_Period')}{period:.8g}"
                    f"{_text(row, 'u_Period')} d")

            epoch = _number(row, 'Epoch')
            if epoch is not None:
                # Quoted as an HJD, while every lightcurve here is in MJD
                log(f"  Epoch = HJD {epoch:.4f}{_text(row, 'u_Epoch')} "
                    f"= MJD {epoch - JD_TO_MJD:.4f}")

            sptype = _text(row, 'Sp')
            if sptype:
                log(f"  SpType = {sptype}")

            oid = _number(row, 'OID')
            if oid is not None:
                log("  https://www.aavso.org/vsx/index.php?view=detail.top&oid="
                    f"{int(oid)}")

            # The nearest entry only: a second one is a neighbour, not a better
            # description of the same star
            if not i:
                for key, name in [('Name', 'vsx_name'), ('Type', 'vsx_type')]:
                    if _text(row, key):
                        config[name] = _text(row, key)

                for key, name in [('Period', 'vsx_period'), ('Epoch', 'vsx_epoch')]:
                    if _number(row, key) is not None:
                        config[name] = _number(row, key)
    else:
        log(f"No VSX entries within {VSX_SR:.0f} arcsec")

    # Catalogues to get photometry
    for catname in ['gaiadr3syn', 'ps1', 'skymapper']:
        ra = config.get('target_ra')
        dec = config.get('target_dec')
        cache_name = f"{catname}_{ra:.4f}_{dec:.4f}.vot"

        # Before the query, so that the line reporting where the data came from
        # falls under the heading of the catalogue it belongs to
        log(f"\n---- {catalogs.catalogs[catname]['name']} ----\n")

        with cached_votable_query(cache_name, basepath, log, catalogs.catalogs[catname]['name'], refresh=refresh_cache) as cache:
            if not cache.hit:
                # Query catalog - only if not cached
                try:
                    cat = cds.vizier_cat(ra, dec, 5, catname, get_distance=True,
                                         log=log)
                    if cat is not None:
                        cache.save(cat)
                    else:
                        cache.save_empty()
                except Exception as e:
                    log(f"Error: could not query VizieR: {e}")
                    continue
            else:
                cat = cache.data

        if not cat or not len(cat):
            log("Nothing found")
            continue

        star = dict(cat[cat['_r'] == np.min(cat['_r'])][0])

        nmags = 0
        for fn in ['B', 'V', 'R', 'I', 'g', 'r', 'i', 'z']:
            if star.get(f'{fn}mag'):
                log(f"{fn} = {star[f'{fn}mag']:.2f} +/- {star[f'e_{fn}mag']:.2f}")
                nmags += 1

        # A match with none of the bands we look at would otherwise leave the
        # section looking as though something had gone wrong
        if not nmags:
            log(f"Matched a source, but it carries none of the magnitudes we use")

        if star.get('Bmag') and star.get('Vmag'):
            B_minus_V = star['Bmag'] - star['Vmag']
            B_minus_V_err = np.hypot(star['e_Bmag'], star['e_Vmag'])
            log(f"(B - V) = {B_minus_V:.3f} +/- {B_minus_V_err:.3f}")
            if config.get('B_minus_V') is None:
                config['B_minus_V'] = B_minus_V

        if star.get('gmag') and star.get('rmag'):
            g_minus_r = star['gmag'] - star['rmag']
            g_minus_r_err = np.hypot(star['e_gmag'], star['e_rmag'])
            log(f"(g - r) = {g_minus_r:.3f} +/- {g_minus_r_err:.3f}")
            if config.get('g_minus_r') is None:
                config['g_minus_r'] = g_minus_r

        # if config.get('B_minus_V') is not None and config.get('g_minus_r') is not None:
            # break

    # Gaia DR3 photometry
    ra = config.get('target_ra')
    dec = config.get('target_dec')
    cache_name = f"gaiadr3_phot_{ra:.4f}_{dec:.4f}.vot"

    log(f"\n---- Gaia DR3 ----\n")

    with cached_votable_query(cache_name, basepath, log, 'Gaia DR3 photometry', refresh=refresh_cache) as cache:
        if not cache.hit:
            # Query Gaia DR3 - only if not cached
            try:
                cat = cds.vizier_cat(ra, dec, 5, 'I/355/gaiadr3',
                                     extra=['_RAJ2000', '_DEJ2000', 'e_Gmag', 'e_BPmag', 'e_RPmag',
                                            'A0', 'b_A0', 'B_A0', 'AG', 'b_AG', 'B_AG',
                                            'Teff', 'b_Teff', 'B_Teff',
                                            'logg', 'b_logg', 'B_logg',
                                            '[Fe/H]', 'b_[Fe/H]', 'B_[Fe/H]',
                                            'RUWE', 'Vbroad', 'VarFlag',
                                            'Source', 'XPsamp', 'RVS'],
                                     get_distance=True, log=log)
                if cat is not None:
                    cache.save(cat)
                else:
                    cache.save_empty()
            except Exception as e:
                log(f"Error: could not query VizieR: {e}")
                cat = None
        else:
            cat = cache.data

    if cat:
        star = dict(cat[cat['_r'] == np.min(cat['_r'])][0])

        for fn in ['G', 'BP', 'RP']:
            if star.get(f'{fn}mag'):
                log(f"{fn} = {star[f'{fn}mag']:.2f} +/- {star[f'e_{fn}mag']:.2f}")

        if star.get('BPmag') and star.get('RPmag'):
            BP_minus_RP = star['BPmag'] - star['RPmag']
            BP_minus_RP_err = np.hypot(star['e_BPmag'], star['e_RPmag'])
            log(f"(BP - RP) = {BP_minus_RP:.3f} +/- {BP_minus_RP_err:.3f}")
            if config.get('BP_minus_RP') is None:
                config['BP_minus_RP'] = BP_minus_RP

        # Extinction to the star itself, fitted from its own spectrum and
        # parallax - unlike the maps below, which integrate the whole column
        # through the Galaxy. Only a subset of Gaia sources has it, and an
        # older cache was written before these columns were asked for.
        for name, label in [('A0', 'A0 (551 nm)'), ('AG', 'A(G)')]:
            value = star.get(name)

            if value is None or not np.isfinite(value):
                continue

            lo, hi = star.get(f'b_{name}'), star.get(f'B_{name}')
            span = (f" [{lo:.3f} ... {hi:.3f}]"
                    if lo is not None and hi is not None
                    and np.isfinite(lo) and np.isfinite(hi) else "")

            log(f"Gaia {label} = {value:.3f}{span} mag")
            config[f'gaia_{name}'] = float(value)

        if 'gaia_A0' not in config and 'A0' not in cat.colnames:
            log("Gaia extinction was not in the cached reply - "
                "tick 'Ignore cache' to fetch it")

        # GSP-Phot's parameters, and the astrometric quality beside them. Kept
        # rather than printed here: they belong with the other modules'
        # answers, further down, where the disagreement between them is the
        # thing worth seeing.
        for key, name in [('Teff', 'gaia_teff'), ('logg', 'gaia_logg'),
                          ('[Fe/H]', 'gaia_feh'), ('RUWE', 'gaia_ruwe'),
                          ('Vbroad', 'gaia_vbroad')]:
            value = _number(star, key)
            if value is None:
                continue
            config[name] = value
            for bound, suffix in [(f'b_{key}', '_lo'), (f'B_{key}', '_hi')]:
                edge = _number(star, bound)
                if edge is not None:
                    config[name + suffix] = edge

        name = _resolve(star, 'VarFlag')
        if name is not None and star[name] is not np.ma.masked:
            config['gaia_varflag'] = str(star[name]).strip()

        # Kept for the sections below, which need the star found here
        if _number(star, 'Source') is not None:
            config['gaia_source'] = int(star['Source'])

        # Said rather than left to silence: most sources have no XP spectrum,
        # and its absence below is otherwise indistinguishable from a failure
        if not _number(star, 'XPsamp') and not _number(star, 'XPcont'):
            log("No XP spectrum was published for this source")
        elif not _number(star, 'XPsamp'):
            log("Only the XP coefficients were published for this source, "
                "so the spectrum is sampled from them")

        if _number(star, 'RVS') == 0:
            log("No RVS spectrum was published for this source")

        # Kept for the distances section below, which turns them into a
        # velocity once it knows how far away the star is
        for key, name in [('pmRA', 'gaia_pmra'), ('pmDE', 'gaia_pmdec'),
                          ('RV', 'gaia_rv')]:
            value = _number(star, key)
            if value is not None:
                config[name] = value

    # Gaia DR3 XP spectrum
    #
    # Published for a fraction of the catalogue only, and the catalogue says
    # which - so nothing is asked for that is known not to be there. The
    # sampled spectrum where it was published, and otherwise the one the
    # coefficients describe, which is also the way round Vizier being down.
    if config.get('gaia_source') and (_number(star, 'XPsamp') or _number(star, 'XPcont')):
        log("\n---- Gaia DR3 XP spectrum ----\n")

        cache_name = f"gaiaxp_{ra:.4f}_{dec:.4f}.vot"

        with cached_votable_query(cache_name, basepath, log, 'Gaia DR3 XP spectrum',
                                  refresh=refresh_cache) as cache:
            if not cache.hit:
                xp = None
                # Whether every service asked answered, so that an empty
                # answer may be cached as one
                answered = True

                if _number(star, 'XPsamp'):
                    try:
                        # Vizier serves the same spectra as the mission archive -
                        # checked point by point, and identical to the precision
                        # they are stored at - which keeps this on the one service
                        # the rest of the step already talks to
                        xp = cds.vizier_region(ra, dec, GAIA_XP_SR,
                                               GAIA_XP_CATALOGUE, log=log)

                        if xp is not None:
                            # A cone this size can hold more than one Gaia source,
                            # each with its own spectrum, so the nearest is taken
                            if 'Source' in xp.colnames and config.get('gaia_source'):
                                wanted = xp['Source'] == config['gaia_source']
                                if np.sum(wanted):
                                    xp = xp[wanted]

                            xp = Table({
                                'wavelength': np.asarray(xp['lambda'], dtype=float),
                                'flux': np.asarray(xp['Flux'], dtype=float),
                                'flux_error': np.asarray(xp['e_Flux'], dtype=float),
                            })
                            xp.sort('wavelength')
                    except Exception as e:
                        log(f"Error: could not fetch the sampled XP spectrum: {e}")
                        answered = False
                        xp = None

                if xp is None and _number(star, 'XPcont'):
                    try:
                        row = _xp_coefficients(config['gaia_source'], log=log)

                        if row is not None:
                            xp = _xp_sampled(row, config['gaia_source'])
                            log("Sampled from the XP coefficients, at the wavelengths "
                                "the archive samples its own spectra at")
                    except Exception as e:
                        log(f"Error: could not get the XP spectrum from its coefficients: {e}")
                        answered = False
                        xp = None

                if xp is not None:
                    cache.save(xp)
                elif answered:
                    cache.save_empty()
            else:
                xp = cache.data

        if xp is not None and len(xp):
            # As Vizier serves it: nanometres, and W/nm/m2. The cache keeps
            # that, being the archive's own answer; what is written out is on
            # the scale every spectrum here is written on.
            lam = np.asarray(xp['wavelength'], dtype=float)
            flux = np.asarray(xp['flux'], dtype=float) * GAIA_XP_TO_CGS
            err = np.asarray(xp['flux_error'], dtype=float) * GAIA_XP_TO_CGS

            log(f"{len(xp)} points from {lam.min():.0f} to {lam.max():.0f} nm")
            log("Sampled from the basis functions Gaia publishes rather than "
                "observed as drawn, at a resolution of some tens - the wiggles "
                "are mostly the reconstruction, not lines")

            # The fluxes run to 1e-14 or so, which no axis should have to say
            scale = 1e-14

            with plots.figure_saver(os.path.join(basepath, 'gaia_xp.png'),
                                    figsize=(8, 4), show=show) as fig:
                ax = fig.add_subplot(1, 1, 1)

                ax.fill_between(lam, (flux - err)/scale, (flux + err)/scale,
                                alpha=0.25, color='#2980b9', lw=0)
                ax.plot(lam, flux/scale, '-', lw=1, color='#2980b9')

                ax.grid(alpha=0.2)
                ax.set_xlabel('Wavelength, nm')
                ax.set_ylabel(r'Flux, $10^{-14}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$')
                ax.set_title(f"{config['target_name']} - Gaia DR3 XP spectrum")

            log("XP spectrum plot saved to file:gaia_xp.png")

            # Both forms, as everything else here is written: the VOTable
            # keeps the units and the column types, the text one opens
            # anywhere
            written = Table({
                'wavelength': lam * GAIA_XP_TO_ANGSTROM,
                'flux': flux,
                'flux_error': err,
            })

            write_spectrum(written, basepath, 'gaia_xp')
            log("XP spectrum written to file:gaia_xp.vot")
            log("XP spectrum written to file:gaia_xp.txt")

    # Gaia DR3 RVS mean spectrum
    #
    # The same shape of thing as the XP spectrum above, from the same release
    # and the same service, and asked for on the same terms: only where the
    # catalogue row says one was published.
    if config.get('gaia_source') and _number(star, 'RVS'):
        log("\n---- Gaia DR3 RVS spectrum ----\n")

        cache_name = f"gaiarvs_{ra:.4f}_{dec:.4f}.vot"

        with cached_votable_query(cache_name, basepath, log, 'Gaia DR3 RVS spectrum',
                                  refresh=refresh_cache) as cache:
            if not cache.hit:
                try:
                    rvs = cds.vizier_region(ra, dec, GAIA_RVS_SR,
                                            GAIA_RVS_CATALOGUE, log=log)

                    if rvs is not None:
                        # A cone this size can hold more than one Gaia source,
                        # each with its own spectrum, so the one this step has
                        # settled on is the one taken
                        if 'Source' in rvs.colnames:
                            wanted = rvs['Source'] == config['gaia_source']
                            if np.sum(wanted):
                                rvs = rvs[wanted]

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
                        rvs = None
                except Exception as e:
                    log(f"Error: could not fetch the RVS spectrum: {e}")
                    rvs = None
            else:
                rvs = cache.data

        if rvs is not None and len(rvs):
            # As Vizier serves it: nanometres, and a flux already divided by
            # its own continuum. The cache keeps that; what is written out is
            # on the wavelength scale every spectrum here is written on, and
            # keeps the flux as it is - there being no flux scale to convert.
            lam = np.asarray(rvs['wavelength'], dtype=float)
            flux = np.asarray(rvs['flux'], dtype=float)
            err = np.asarray(rvs['flux_error'], dtype=float)

            transits = (_number(rvs[0], 'transits')
                        if 'transits' in rvs.colnames else None)

            log(f"{len(rvs)} points from {lam.min():.1f} to {lam.max():.1f} nm"
                + (f", combined from {int(transits)} transits"
                   if transits else ''))
            log("Continuum normalised rather than flux calibrated, as the "
                "mission publishes it - the numbers run about one")

            with plots.figure_saver(os.path.join(basepath, 'gaia_rvs.png'),
                                    figsize=(8, 4), show=show) as fig:
                ax = fig.add_subplot(1, 1, 1)

                ax.fill_between(lam, flux - err, flux + err,
                                alpha=0.25, color='#c2185b', lw=0)
                ax.plot(lam, flux, '-', lw=0.8, color='#c2185b')

                # The three lines the window was chosen for, and which the
                # radial velocities are measured from
                for line in GAIA_RVS_CA_TRIPLET:
                    ax.axvline(line, color='#7f8c8d', lw=0.6, ls='--', alpha=0.6)

                ax.grid(alpha=0.2)
                ax.set_xlabel('Wavelength, nm')
                ax.set_ylabel('Flux, relative to the continuum')
                ax.set_title(f"{config['target_name']} - Gaia DR3 RVS spectrum"
                             "  (dashed: Ca II triplet)")

            log("RVS spectrum plot saved to file:gaia_rvs.png")

            write_spectrum(Table({
                'wavelength': lam * GAIA_RVS_TO_ANGSTROM,
                'flux': flux,
                'flux_error': err,
            }), basepath, 'gaia_rvs', calibrated=False)

            log("RVS spectrum written to file:gaia_rvs.vot")
            log("RVS spectrum written to file:gaia_rvs.txt")

    # Gaia DR3 astrophysical parameters
    #
    # Gaia does not publish one temperature but several, from modules that
    # disagree by thousands of kelvin about the same star, and which of them is
    # right depends on what the star turns out to be. GSP-Phot is the one
    # nearly every source has, fitted from the BP/RP spectrum, the parallax and
    # G together - but it is trained across the whole Hertzsprung-Russell
    # diagram at once, and it is at its worst exactly where fitting a spectral
    # energy distribution is hardest: a hot star behind dust, where temperature
    # and reddening buy each other off and a reddened B star is hard to tell
    # from an unreddened F one. ESP-HS is the module built for the hot stars
    # and is the one to believe there; GSP-Spec works from the RVS spectrum, so
    # it is spectroscopic rather than photometric, and is the one to believe
    # for the bright cool ones.
    #
    # They are printed together and named, so that the disagreement is on the
    # page instead of a single number being taken on trust. Two other modules
    # are worth the same treatment: ESP-ELS says whether Gaia saw the star in
    # emission, which for a Be star is the whole story and changes what any of
    # the temperatures mean; and MSC fits two stars at once, so where it has an
    # answer the single-star parameters above describe something that is not
    # there.
    ra = config.get('target_ra')
    dec = config.get('target_dec')
    cache_name = f"gaiadr3_params_{ra:.4f}_{dec:.4f}.vot"

    log("\n---- Gaia DR3 astrophysical parameters ----\n")

    def _span(row, key, fmt, lo_key=None, hi_key=None):
        """A value with whatever interval the catalogue quotes for it.

        Apsis reports some parameters with a confidence interval (b_ and B_
        columns) and others with a symmetric error (e_), so both are accepted
        and whichever is there is shown.
        """
        value = _number(row, key)
        if value is None:
            return None, ''

        lo = _number(row, lo_key or f'b_{key}')
        hi = _number(row, hi_key or f'B_{key}')
        if lo is not None and hi is not None:
            return value, f' [{fmt % lo} ... {fmt % hi}]'

        err = _number(row, f'e_{key}')
        if err is not None:
            return value, f' +/- {fmt % err}'

        return value, ''

    # GSP-Phot came with the photometry above, having been read out of the main
    # table; it is shown here so the modules stand side by side.
    if config.get('gaia_teff') is not None:
        lo, hi = config.get('gaia_teff_lo'), config.get('gaia_teff_hi')
        span = f" [{lo:.0f} ... {hi:.0f}]" if lo and hi else ''
        log(f"GSP-Phot Teff = {config['gaia_teff']:.0f}{span} K")
        for key, label, fmt in [('gaia_logg', 'log g', '{:.2f}'),
                                ('gaia_feh', '[Fe/H]', '{:+.2f}')]:
            if config.get(key) is not None:
                lo, hi = config.get(key + '_lo'), config.get(key + '_hi')
                span = (f" [{lo:.2f} ... {hi:.2f}]"
                        if lo is not None and hi is not None else '')
                log(f"GSP-Phot {label} = {fmt.format(config[key])}{span}")

    with cached_votable_query(cache_name, basepath, log,
                              'Gaia DR3 astrophysical parameters',
                              refresh=refresh_cache) as cache:
        if not cache.hit:
            try:
                cat = cds.vizier_cat(
                    ra, dec, 5, 'I/355/paramp',
                    extra=['_RAJ2000', '_DEJ2000',
                           'Teff-HS', 'e_Teff-HS', 'logg-HS', 'e_logg-HS',
                           'A0-HS', 'e_A0-HS', 'vsini-HS', 'e_vsini-HS',
                           'Teff-S', 'b_Teff-S', 'B_Teff-S',
                           'logg-S', 'b_logg-S', 'B_logg-S',
                           '[Fe/H]-S', 'b_[Fe/H]-S', 'B_[Fe/H]-S',
                           '[alpha/Fe]-S',
                           'ClassELS', 'SpType-ELS', 'Teff-UCD', 'e_Teff-UCD',
                           'Age-Flame', 'b_Age-Flame', 'B_Age-Flame',
                           'Teff1-MSC', 'Teff2-MSC', 'logg1-MSC', 'logg2-MSC',
                           'A0-MSC', 'Dist-MSC', 'Flag-MSC'],
                    get_distance=True, log=log)
                if cat is not None:
                    cache.save(cat)
                else:
                    cache.save_empty()
            except Exception as e:
                log(f"Error: could not query VizieR: {e}")
                cat = None
        else:
            cat = cache.data

    if cat:
        params = cat[cat['_r'] == np.min(cat['_r'])][0]

        # ESP-HS - the hot-star module, and the temperature to prefer for
        # anything earlier than about A
        teff_hs, span = _span(params, 'Teff-HS', '%.0f')
        if teff_hs is not None:
            log(f"ESP-HS Teff = {teff_hs:.0f}{span} K  (the hot-star module)")
            config['gaia_teff_esphs'] = teff_hs

        for key, label, fmt, name in [
                ('logg-HS', 'ESP-HS log g', '%.2f', 'gaia_logg_esphs'),
                ('A0-HS', 'ESP-HS A0', '%.3f', 'gaia_a0_esphs'),
                ('vsini-HS', 'ESP-HS v sin i', '%.0f', 'gaia_vsini')]:
            value, span = _span(params, key, fmt)
            if value is None:
                continue
            unit = ' mag' if 'A0' in key else (' km/s' if 'vsini' in key else '')
            log(f"{label} = {fmt % value}{span}{unit}")
            config[name] = value

        # GSP-Spec - from the RVS spectrum, so an actual spectroscopic
        # measurement rather than a fit to colours
        teff_s, span = _span(params, 'Teff-S', '%.0f')
        if teff_s is not None:
            log(f"GSP-Spec Teff = {teff_s:.0f}{span} K  (from the RVS spectrum)")
            config['gaia_teff_gspspec'] = teff_s

        for key, label, fmt, name in [
                ('logg-S', 'GSP-Spec log g', '%.2f', 'gaia_logg_gspspec'),
                ('[Fe/H]-S', 'GSP-Spec [Fe/H]', '%+.2f', 'gaia_feh_gspspec'),
                ('[alpha/Fe]-S', 'GSP-Spec [alpha/Fe]', '%+.2f', None)]:
            value, span = _span(params, key, fmt)
            if value is None:
                continue
            log(f"{label} = {fmt % value}{span}")
            if name:
                config[name] = value

        # ESP-ELS - whether Gaia saw the star in emission. For a Be star this
        # is not a detail: the disc fills the Balmer lines and adds an infrared
        # excess, so every temperature above was fitted to a spectrum the
        # photosphere alone does not explain.
        for key, label, name in [('ClassELS', 'ESP-ELS class', 'gaia_els_class'),
                                 ('SpType-ELS', 'ESP-ELS spectral type',
                                  'gaia_els_type')]:
            name = _resolve(params, key)
            if name is None or params[name] is np.ma.masked:
                continue
            value = str(params[name]).strip()
            if not value:
                continue
            log(f"{label} = {value}")
            config[name] = value

        # Said rather than left to silence: where the star looks hot and the
        # hot-star module has no answer for it, GSP-Phot is all Gaia offers -
        # and GSP-Phot is the module least to be trusted in exactly that
        # regime, so the reader should know that is what they are holding.
        if teff_hs is None:
            looks_hot = ((config.get('gaia_teff') or 0) > 10000
                         or str(config.get('gaia_els_type', '')).upper()[:1]
                         in ('O', 'B', 'A'))
            if looks_hot:
                log("ESP-HS has no answer for this source, so GSP-Phot above "
                    "is the only temperature Gaia gives - and it is the "
                    "weakest of the modules for a hot, reddened star")

        # ESP-UCD, for the coolest things Gaia parametrises
        teff_ucd, span = _span(params, 'Teff-UCD', '%.0f')
        if teff_ucd is not None:
            log(f"ESP-UCD Teff = {teff_ucd:.0f}{span} K  (ultracool dwarfs)")
            config['gaia_teff_ucd'] = teff_ucd

        age, span = _span(params, 'Age-Flame', '%.2f')
        if age is not None:
            log(f"FLAME age = {age:.2f}{span} Gyr")
            config['gaia_age'] = age

        # MSC fits two stars to the BP/RP spectrum. It is run on every source
        # and always has an answer, so its presence is not a detection and the
        # numbers are not evidence of a companion - what makes it worth
        # printing is when it disagrees with the single-star modules badly
        # enough to say that none of them has fitted the star properly. RUWE
        # below is the independent check.
        teff1 = _number(params, 'Teff1-MSC')
        teff2 = _number(params, 'Teff2-MSC')
        if teff1 is not None and teff2 is not None:
            flag = (f", flags {int(_number(params, 'Flag-MSC'))}"
                    if _number(params, 'Flag-MSC') is not None else '')
            log(f"MSC two-star fit: Teff = {teff1:.0f} + {teff2:.0f} K{flag}"
                f"  (fitted for every source - not a detection by itself)")
            config['gaia_msc_teff1'] = teff1
            config['gaia_msc_teff2'] = teff2

    # Gaia DR4
    #
    # The 66 months of the whole nominal mission against DR3's 34: better
    # astrometry and photometry, and every module of the astrophysical
    # parameters run again. Where DR4 has an answer it replaces DR3's in the
    # config, which is what the sections below and the other steps read; where
    # it has none, DR3's stands. The spectra above, the epoch photometry and
    # the Bailer-Jones distances stay DR3, as does gaia_source, which they are
    # looked up by: a DR4 source_id is not always DR3's, and is kept apart
    # under gaia_dr4_source.
    log("\n---- Gaia DR4 ----\n")

    def _dr4(key, value, label, fmt, unit='', span=''):
        """Keep a DR4 value under a DR3 key, saying what DR3 had there."""
        old = config.get(key)
        was = (f"  (DR3: {fmt % old})"
               if isinstance(old, (int, float, np.number)) else '')
        log(f"{label} = {fmt % value}{span}{unit}{was}")
        config[key] = value

    # How far a moving star travels between J2000 and DR4's epoch
    pm3 = np.hypot(config.get('gaia_pmra') or 0, config.get('gaia_pmdec') or 0)
    sr = max(GAIA_DR4_CONE, GAIA_DR4_SR + pm3 * 1e-3 * (GAIA_DR4_EPOCH - 2000))

    cache_name = f"gaiadr4_phot_{ra:.4f}_{dec:.4f}.vot"

    with cached_votable_query(cache_name, basepath, log, 'Gaia DR4 catalogue',
                              refresh=refresh_cache) as cache:
        if not cache.hit:
            try:
                cat4 = _gaia_dr4_query(
                    f"SELECT {', '.join(GAIA_DR4_COLUMNS)} "
                    "FROM gaiadr4.gaia_source WHERE 1 = CONTAINS("
                    "POINT('ICRS', ra, dec), "
                    f"CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {sr / 3600:.7f}))",
                    'Gaia DR4 catalogue', log=log, key='gaiadr4.gaia_source')
                if cat4 is not None and len(cat4):
                    cache.save(cat4)
                else:
                    cache.save_empty()
                    cat4 = None
            except Exception as e:
                log(f"Error: could not query Gaia DR4: {e}")
                cat4 = None
        else:
            cat4 = cache.data

    # The archive spells some columns in capitals - SOURCE_ID - and the mirror
    # need not spell them the same way
    if cat4:
        cat4.rename_columns(cat4.colnames, [_.lower() for _ in cat4.colnames])

    star4 = None

    if cat4:
        # Back to J2000, where the target's coordinates are, before the
        # nearest is taken
        dt = np.asarray(cat4['ref_epoch'], dtype=float) - 2000
        pmra4, pmdec4 = [np.nan_to_num(np.ma.filled(
            np.ma.asarray(cat4[key], dtype=float), 0.0)) for key in ('pmra', 'pmdec')]
        dec0 = np.asarray(cat4['dec'], dtype=float) - pmdec4 * dt / 3.6e6
        ra0 = (np.asarray(cat4['ra'], dtype=float)
               - pmra4 * dt / 3.6e6 / np.cos(np.deg2rad(dec0)))
        r = SkyCoord(ra0, dec0, unit='deg').separation(
            SkyCoord(ra, dec, unit='deg')).arcsec

        if np.min(r) <= GAIA_DR4_SR:
            star4 = cat4[int(np.argmin(r))]
            log(f"Gaia DR4 {int(star4['source_id'])} at {np.min(r):.2f} arcsec")
        else:
            log(f"No Gaia DR4 source within {GAIA_DR4_SR:.0f} arcsec")

    if star4 is not None:
        config['gaia_dr4_source'] = int(star4['source_id'])

        for fn in ['g', 'bp', 'rp']:
            mag = _number(star4, f'phot_{fn}_mean_mag')
            snr = _number(star4, f'phot_{fn}_mean_flux_over_error')
            if mag is not None:
                err = f" +/- {1.0857 / snr:.3f}" if snr else ''
                log(f"{fn.upper()} = {mag:.3f}{err}")

        value = _number(star4, 'bp_rp')
        if value is not None:
            _dr4('BP_minus_RP', value, '(BP - RP)', '%.3f')

        plx = _number(star4, 'parallax')
        if plx is not None:
            err = _number(star4, 'parallax_error')
            log(f"Parallax = {plx:.4f}" + (f" +/- {err:.4f}" if err else '') + " mas")
            config['gaia_dr4_parallax'] = plx
            if err is not None:
                config['gaia_dr4_parallax_error'] = err

        for key, name, label, fmt, unit in [
                ('pmra', 'gaia_pmra', 'pmRA*', '%+.3f', ' mas/yr'),
                ('pmdec', 'gaia_pmdec', 'pmDE', '%+.3f', ' mas/yr'),
                ('radial_velocity', 'gaia_rv', 'RV', '%+.2f', ' km/s'),
                ('ruwe', 'gaia_ruwe', 'RUWE', '%.2f', ''),
                ('vbroad', 'gaia_vbroad', 'Line broadening', '%.0f', ' km/s')]:
            value = _number(star4, key)
            if value is not None:
                _dr4(name, value, label, fmt, unit)

        flag = _text(star4, 'phot_variable_flag')
        if flag:
            config['gaia_varflag'] = flag
        varclass = _text(star4, 'phot_variable_best_class')
        if varclass:
            log(f"Variability class = {varclass}")
            config['gaia_dr4_varclass'] = varclass

        # The astrophysical parameters, by the source just found
        cache_name = f"gaiadr4_params_{ra:.4f}_{dec:.4f}.vot"
        source4 = config['gaia_dr4_source']

        with cached_votable_query(cache_name, basepath, log,
                                  'Gaia DR4 astrophysical parameters',
                                  refresh=refresh_cache) as cache:
            if not cache.hit:
                try:
                    columns = []
                    for alias, col, *_ in GAIA_DR4_PARAMS:
                        columns.append(f"{alias}.{col}")
                        if alias in ('x', 'r') and col != 'teff_espucd':
                            # The interval each is quoted with
                            lower = (col.replace('_calib', '_lower_calib')
                                     if col.endswith('_calib') else col + '_lower')
                            columns += [f"{alias}.{lower}",
                                        f"{alias}.{lower.replace('_lower', '_upper')}"]
                    columns += ['x.spectraltype_espels', 'e.classlabel_espels']

                    params4 = _gaia_dr4_query(
                        f"SELECT {', '.join(columns)} "
                        "FROM gaiadr4.gaia_source AS g "
                        "LEFT OUTER JOIN gaiadr4.ap_xp AS x ON x.source_id = g.source_id "
                        "LEFT OUTER JOIN gaiadr4.ap_hot AS h ON h.source_id = g.source_id "
                        "LEFT OUTER JOIN gaiadr4.ap_rvs AS r ON r.source_id = g.source_id "
                        "LEFT OUTER JOIN gaiadr4.ap_emission AS e ON e.source_id = g.source_id "
                        f"WHERE g.source_id = {source4}",
                        'Gaia DR4 astrophysical parameters', log=log,
                        key='gaiadr4.ap')
                    if params4 is not None and len(params4):
                        cache.save(params4)
                    else:
                        cache.save_empty()
                        params4 = None
                except Exception as e:
                    log(f"Error: could not query the Gaia DR4 astrophysical "
                        f"parameters: {e}")
                    params4 = None
            else:
                params4 = cache.data

        if params4:
            params4.rename_columns(params4.colnames,
                                   [_.lower() for _ in params4.colnames])
            p4 = params4[0]

            for alias, col, name, label, fmt, unit in GAIA_DR4_PARAMS:
                value = _number(p4, col)
                if value is None:
                    continue

                lower = (col.replace('_calib', '_lower_calib')
                         if col.endswith('_calib') else col + '_lower')
                lo = _number(p4, lower)
                hi = _number(p4, lower.replace('_lower', '_upper'))
                span = (f" [{fmt % lo} ... {fmt % hi}]"
                        if lo is not None and hi is not None else '')

                _dr4(name, value, label, fmt, unit, span)

                if span:
                    # Bounds kept as the DR3 sections keep them, for GSP-Phot
                    if name in ('gaia_teff', 'gaia_logg', 'gaia_feh'):
                        config[name + '_lo'] = lo
                        config[name + '_hi'] = hi
                elif name in ('gaia_teff', 'gaia_logg', 'gaia_feh'):
                    # DR3's interval belongs to DR3's value, not this one
                    config.pop(name + '_lo', None)
                    config.pop(name + '_hi', None)

            for col, name, label in [
                    ('classlabel_espels', 'gaia_els_class', 'ESP-ELS class'),
                    ('spectraltype_espels', 'gaia_els_type', 'ESP-ELS spectral type')]:
                value = _text(p4, col)
                if value:
                    log(f"{label} = {value}")
                    config[name] = value

    elif cat4 is None:
        log("Nothing from Gaia DR4 - DR3 values are used throughout")

    # What the numbers above are worth. RUWE is the astrometric fit quality:
    # above about 1.4 the single-star astrometric solution did not work, which
    # usually means an unresolved companion - and then the parallax, and every
    # distance and radius that rests on it, is not to be trusted either.
    ruwe = config.get('gaia_ruwe')
    if ruwe is not None:
        note = ("  - the single-star astrometric solution is poor, "
                "so the parallax may be too" if ruwe > 1.4 else "")
        log(f"RUWE = {ruwe:.2f}{note}")

    if config.get('gaia_vbroad') is not None:
        log(f"Line broadening = {config['gaia_vbroad']:.0f} km/s")

    if config.get('gaia_varflag'):
        log(f"Gaia photometric variability flag: {config['gaia_varflag']}")

    # Gaia DR3 distances by Bailer-Jones
    ra = config.get('target_ra')
    dec = config.get('target_dec')
    cache_name = f"gaiadr3_dist_{ra:.4f}_{dec:.4f}.vot"

    log(f"\n---- Gaia DR3 distances ----\n")

    with cached_votable_query(cache_name, basepath, log, 'Gaia DR3 distances', refresh=refresh_cache) as cache:
        if not cache.hit:
            # Query Gaia DR3 distances - only if not cached
            try:
                cat = cds.vizier_cat(ra, dec, 5, 'I/352/gedr3dis',
                                     extra=['_RAJ2000', '_DEJ2000'],
                                     get_distance=True, log=log)
                if cat is not None:
                    cache.save(cat)
                else:
                    cache.save_empty()
            except Exception as e:
                log(f"Error: could not query VizieR: {e}")
                cat = None
        else:
            cat = cache.data

    if cat:
        star = cat[cat['_r'] == np.min(cat['_r'])][0]

        if star['rgeo']:
            # Named, as it is not a parallax turned upside down but the
            # geometric distance Bailer-Jones et al. infer from it with a prior
            log(f"Gaia DR3 distance is {star['rgeo']:.1f} [{star['b_rgeo']:.1f} ... {star['B_rgeo']:.1f}] pc"
                f" (geometric, Bailer-Jones et al. 2021)")

            # Kept for the three-dimensional dust below, which needs to know
            # how far into the column the star sits
            config['gaia_distance'] = float(star['rgeo'])
            config['gaia_distance_lo'] = float(star['b_rgeo'])
            config['gaia_distance_hi'] = float(star['B_rgeo'])

            log(f"Height above Galactic plane is {star['rgeo']*np.abs(np.sin(np.deg2rad(config.get('target_b')))):.1f} pc")

            # How it moves. The proper motion came from the main Gaia table
            # further up; here it can finally be turned into a velocity, the
            # distance being what the two need to be combined.
            pmra, pmdec = config.get('gaia_pmra'), config.get('gaia_pmdec')

            if pmra is not None and pmdec is not None:
                pm = np.hypot(pmra, pmdec)

                # Position angle of the motion, from north through east
                angle = np.degrees(np.arctan2(pmra, pmdec)) % 360

                log(f"Proper motion is {pm:.3f} mas/yr at {angle:.0f} deg")
                log(f"  pmRA* = {pmra:+.3f} mas/yr")
                log(f"  pmDE = {pmdec:+.3f} mas/yr)")

                # 4.74 km/s is one arcsec per year at one parsec
                vt = PM_TO_KMS * pm * 1e-3 * star['rgeo']
                log(f"Transverse velocity is {vt:.1f} km/s")

                rv = config.get('gaia_rv')

                if rv is not None:
                    log(f"Radial velocity is {rv:+.1f} km/s (Gaia RVS)")
                    log(f"Full spatial velocity is {np.hypot(vt, rv):.1f} km/s")
                else:
                    log("No RVS radial velocity, so this is the whole of the "
                        "motion that can be seen")

            # Galaxy map
            from matplotlib import image
            from PIL import Image
            import urllib

            # url = 'https://upload.wikimedia.org/wikipedia/commons/thumb/1/12/Artist%27s_impression_of_the_Milky_Way_%28updated_-_annotated%29.jpg/1024px-Artist%27s_impression_of_the_Milky_Way_%28updated_-_annotated%29.jpg'
            # galaxy_image = np.array(Image.open(urllib.request.urlopen(url)))
            path = '1024px-Artist\'s_impression_of_the_Milky_Way_(updated_-_annotated).jpg'
            galaxy_image = np.array(Image.open(path))

            # Plot Galaxy map
            with plots.figure_saver(os.path.join(basepath, 'galaxy_map.png'), figsize=(8, 8), show=show) as fig:
                ax = fig.add_subplot(1, 1, 1)
                ax.axis('off')

                img = 1 - galaxy_image / 255
                ax.imshow(img, origin='upper')

                x0,y0 = 998 * 1024/2000, 1381 * 1024/2000
                scale_ly = 295/20000 * 1024/2000 # pixels per lightyear
                scale = scale_ly * 1000 / 0.306601 # pixels per kpc
                # ax.plot(x0, y0, 'ro')
                # ax.plot(x0, y0 + scale_ly*20000, 'ro')

                l = config.get('target_l')
                b = config.get('target_b')
                r = star['rgeo'] / 1000
                x = x0 - scale * r * np.cos(np.deg2rad(b)) * np.sin(np.deg2rad(l))
                y = y0 - scale * r * np.cos(np.deg2rad(b)) * np.cos(np.deg2rad(l))

                z = scale * r * np.sin(np.deg2rad(b))

                ax.plot([x, x], [y-z, y], '.-', color='yellow', markeredgecolor='black')
                ax.scatter(x, y-z, marker='*', color='yellow', edgecolor='black', alpha=1, s=200, label=config.get('target_name'), zorder=100)

                ax.scatter(x0, y0, marker='o', color='lightgreen', edgecolor='black', s=30, label='Sun')
                ax.legend()

            log("Galaxy map with object position saved to file:galaxy_map.png")

    # Interstellar reddening from the two-dimensional maps
    ra = config.get('target_ra')
    dec = config.get('target_dec')
    cache_name = f"dust_{ra:.4f}_{dec:.4f}.vot"

    log("\n---- Interstellar reddening ----\n")

    with cached_votable_query(cache_name, basepath, log, 'IRSA dust maps',
                              refresh=refresh_cache) as cache:
        if not cache.hit:
            try:
                res = IrsaDust.get_query_table(
                    SkyCoord(ra, dec, unit='deg'), section='ebv')

                # IRSA names its columns with spaces in them, which a VOTable
                # turns into underscores on the way back out, so the few
                # numbers worth keeping are copied into a table of our own
                cat = Table({
                    'ebv_sfd': [float(res['ext SFD ref'][0])],
                    'ebv_sfd_std': [float(res['ext SFD std'][0])],
                    'ebv_sf11': [float(res['ext SandF ref'][0])],
                    'ebv_sf11_std': [float(res['ext SandF std'][0])],
                })
                cache.save(cat)
            except Exception as e:
                log(f"Error: could not reach the IRSA dust service: {e}")
                cat = None
        else:
            cat = cache.data

    if cat is not None and len(cat):
        row = cat[0]

        # The whole column through the Galaxy, so an upper limit for anything
        # inside it - which is most things. Schlafly & Finkbeiner recalibrated
        # Schlegel, Finkbeiner & Davis downwards by some 14 per cent.
        log(f"E(B-V) = {row['ebv_sf11']:.4f} +/- {row['ebv_sf11_std']:.4f} "
            f"(Schlafly & Finkbeiner 2011)")
        log(f"E(B-V) = {row['ebv_sfd']:.4f} +/- {row['ebv_sfd_std']:.4f} "
            f"(Schlegel, Finkbeiner & Davis 1998)")
        log("  integrated through the whole Galaxy, so an upper limit if inside")

        config['ebv_sf11'] = float(row['ebv_sf11'])
        config['ebv_sfd'] = float(row['ebv_sfd'])

        # A0 is very nearly A(V), so the two are worth comparing: a star well
        # in front of the dust shows much less than the full column
        if config.get('gaia_A0') is not None:
            full = 3.1 * row['ebv_sf11']
            log(f"  Gaia sees A0 = {config['gaia_A0']:.3f} mag towards the star "
                f"itself, against {full:.3f} mag for the full column at R(V) = 3.1")

            # Nothing interstellar can redden a star by more than the whole
            # column in front of it. Gaia's figure is fitted from the spectrum
            # assuming an ordinary stellar atmosphere, and comes out too large
            # for anything that is not one - a star with a disc around it, a
            # blend, an unresolved binary - where it is also degenerate with
            # temperature.
            if config['gaia_A0'] > full + 0.1:
                log("  which is more than the Galaxy holds in that direction, so "
                    "the fit is not measuring interstellar dust alone - expected "
                    "for a star with circumstellar material, a blend or a binary")

    # The same thing in three dimensions
    #
    # The maps above integrate the whole column through the Galaxy; these are
    # resolved in distance, so they can say how much of that column lies in
    # front of the star. They are optional - several gigabytes of data behind an
    # optional dependency - and where they are not installed nothing is said of
    # them at all, rather than a missing dependency being reported at every run.
    #
    # Two of them, tried in turn. Edenhofer et al. (2023) resolves the nearby
    # dust far better and is read wherever it reaches, but it ends at 1.25 kpc,
    # and most things with a distance are behind that; Bayestar2019 is coarser
    # but runs to 60 kpc, and takes over for a star the first cannot be read at,
    # or where the first is missing altogether. It is only read then, its index
    # being the slow part of either of them.
    #
    # Filled in below and read by the band table after it: the extinction to
    # the star, the sign it is only a limit in where it is one, and the map it
    # was taken from
    av_3d, av_3d_limit, av_3d_label = None, '', ''

    distance = config.get('gaia_distance')

    # Every map that loaded and has anything to say here, as (profile,
    # distances, A(V)), and the one the star itself is read off
    profiles = []
    chosen = None

    for label, module, make_profile in DUST_3D_MAPS:
        try:
            profile = make_profile(config['target_l'], config['target_b'])
        except ImportError:
            # Not installed, which is not worth a line of its own
            continue
        except Exception as e:
            log(f"Warning: the {label} map could not be loaded "
                f"({e}) - {module}.fetch() downloads its data")
            continue

        dist = np.geomspace(profile.inner, profile.outer, EDENHOFER_POINTS)
        av = np.atleast_1d(profile.extinction_at(dist))

        # Bayestar is built out of Pan-STARRS photometry and answers NaN
        # throughout for the quarter of the sky that survey never saw
        if not np.any(np.isfinite(av)):
            log(f"The {profile.label} map does not cover this line of sight")
            continue

        profiles.append((profile, dist, av))

        # The first map that actually reaches the star wins, and where there is
        # no distance to reach there is nothing a second map could add; the
        # rest are not even loaded
        if distance is None or profile.inner <= distance <= profile.outer:
            chosen = profiles[-1]
            break

    # Nothing covers it - too near, or too far for both - so the nearest thing
    # to an answer is the first map read as a limit, which is what it was
    # before the second one was there to try
    if chosen is None and profiles:
        chosen = profiles[0]

    if chosen is not None:
        profile, dist, av = chosen

        av_star = (float(profile.extinction_at(distance))
                   if distance is not None else None)

        if av_star is not None and not np.isfinite(av_star):
            av_star = None

        # Whether the star is somewhere the map can actually be read at, rather
        # than in front of its innermost shell or behind it all
        inside = av_star is not None and profile.inner <= distance <= profile.outer

        log("")

        if av_star is not None:
            config['av_3d'] = av_star
            config['ebv_3d'] = av_star / profile.rv
            config['dust_3d_map'] = profile.label

            av_3d = av_star
            av_3d_limit = '' if inside else ('<' if distance < profile.inner else '>')
            av_3d_label = profile.label

            log(f"Target distance is {distance:.0f} pc")

            # Every map that was tried, so that a fallback shows why it was
            # fallen back to
            for other, _, _ in profiles:
                log(f"{other.label} 3D map valid between {other.inner:.0f} pc "
                    f"to {other.outer/1000:.2f} kpc"
                    + ("" if other is profile else ", and the star is outside it"))

            if inside:
                log(f"E(B-V) = {av_star/profile.rv:.4f}, A(V) = {av_star:.3f}")
            elif distance < profile.inner:
                log(f"E(B-V) < {av_star/profile.rv:.4f}, A(V) < {av_star:.3f}")
            else:
                log(f"E(B-V) > {av_star/profile.rv:.4f}, A(V) > {av_star:.3f}")

            # Which of them the numbers above are - worth saying only where
            # more than one was read
            if len(profiles) > 1:
                log(f"  from {profile.label}")

        if inside:
            lo = float(profile.extinction_at(config['gaia_distance_lo']))
            hi = float(profile.extinction_at(config['gaia_distance_hi']))
            log(f"  A(V) spans [{lo:.3f} ... {hi:.3f}] mag over the distance interval")

        if np.isfinite(av[-1]):
            log(f"  Total map A(V) = {av[-1]:.3f} mag in this direction")

            if inside and av[-1] > 0:
                log(f"  the star sits in front of "
                    f"{100*(1 - av_star/av[-1]):.0f}% of it")

        with plots.figure_saver(os.path.join(basepath, 'dust_3d.png'),
                                figsize=(8, 5), show=show) as fig:
            ax = fig.add_subplot(1, 1, 1)

            # Every map that was read, not just the one quoted: where they
            # overlap, how far apart they run is the honest uncertainty
            for other, other_dist, other_av in profiles:
                ax.plot(other_dist, other_av, '-', color=other.colour,
                        label=other.label)

            # Where the star stands, marked on the profile where the map
            # covers it and left as a bare line where it does not
            if distance is not None:
                ax.axvspan(config['gaia_distance_lo'],
                           config['gaia_distance_hi'],
                           color='0.5', alpha=0.2)
                ax.axvline(distance, ls='--', color='0.4', lw=1)

            if inside:
                ax.plot(distance, av_star, '*', color='yellow',
                        markeredgecolor='black', markersize=16, zorder=10,
                        label=config.get('target_name'))

            # The whole column, which the profiles should approach from
            # below and never cross
            if config.get('ebv_sf11') is not None:
                ax.axhline(3.1 * config['ebv_sf11'], ls=':',
                           color='#c0392b',
                           label='Schlafly & Finkbeiner, whole Galaxy')

            # And what Gaia fits for the star itself, which should agree
            # with the profile where it is read
            if config.get('gaia_A0') is not None:
                ax.axhline(config['gaia_A0'], ls='-.', color='#16a085',
                           label='Gaia A0')

            ax.set_xscale('log')
            ax.set_xlabel('Distance, pc')
            ax.set_ylabel('A(V), mag')
            ax.set_title('Extinction along the line of sight')
            ax.grid(alpha=0.2)
            ax.legend(loc='best', fontsize='small')

        log("Extinction profile saved to file:dust_3d.png")
        log("")

    # Extinction band by band
    cache_name = f"dustext_{ra:.4f}_{dec:.4f}.vot"

    with cached_votable_query(cache_name, basepath, log, 'IRSA extinction table',
                              refresh=refresh_cache) as cache:
        if not cache.hit:
            try:
                ext = IrsaDust.get_extinction_table(SkyCoord(ra, dec, unit='deg'))
                # A byte string in a VOTable comes back as bytes, so the names
                # are settled here rather than at every use
                ext['Filter_name'] = [str(_) for _ in ext['Filter_name']]
                cache.save(ext)
            except Exception as e:
                log(f"Error: could not fetch the extinction table: {e}")
                ext = None
        else:
            ext = cache.data

    if ext is not None and len(ext):
        rows = {str(r['Filter_name']).strip(): r for r in ext}
        anchor = rows.get(DUST_ANCHOR)

        # Gaia and the three-dimensional map each measure how much extinction
        # there is towards the star; this table measures how it is distributed
        # across the bands. Scaling the second by either of the first gives the
        # star's own extinction band by band, on the assumption that the law
        # has the usual shape and only the amount differs - which is the
        # assumption behind any such table.
        coeff = float(anchor['A_over_E_B_V_SandF']) if anchor is not None else 0

        scale = (config['gaia_A0'] / coeff
                 if coeff > 0 and config.get('gaia_A0') is not None else None)
        scale_3d = av_3d / coeff if coeff > 0 and av_3d is not None else None

        log("")
        log(f"  {'band':10s} {'A(Gaia)':>9s} {'A(3D)':>9s} {'A(SF11)':>9s} "
            f"{'A(SFD)':>9s}")

        for name in DUST_FILTERS:
            row = rows.get(name)

            if row is None:
                continue

            law = float(row['A_over_E_B_V_SandF'])

            gaia = f"{law * scale:9.3f}" if scale is not None else f"{'-':>9s}"
            three = (f"{av_3d_limit + f'{law * scale_3d:.3f}':>9s}"
                     if scale_3d is not None else f"{'-':>9s}")

            log(f"  {name:10s} {gaia} {three} {float(row['A_SandF']):9.3f} "
                f"{float(row['A_SFD']):9.3f}")

        log("")
        log("  A(Gaia) is the star's own extinction, from its A0 spread over the")
        log("  bands by the same law; A(3D) is the dust in front of it, spread")
        log("  the same way; the other two are the whole column through the")
        log("  Galaxy, on the two calibrations of the same map.")

        if scale_3d is not None:
            log(f"  A(3D) comes from {av_3d_label}, written on this law rather")
            log("  than the one that map is defined by, and < or > marks a star")
            log("  outside the distances it covers.")

    # Pan-STARRS DR2 warp photometry
    log("\n---- Pan-STARRS DR2 warp photometry ----\n")

    ra = config.get('target_ra')
    dec = config.get('target_dec')
    cache_name = f"ps1_warp_{ra:.4f}_{dec:.4f}.vot"

    with cached_votable_query(cache_name, basepath, log, 'Pan-STARRS DR2 warp', refresh=refresh_cache) as cache:
        if not cache.hit:
            # Query Pan-STARRS DR2 - only if not cached
            try:
                res = requests.get('https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/detection.csv',
                                   timeout=120,
                                   params={'ra': ra, 'dec': dec, 'radius': 2/3600, 'format': 'csv',
                                          'columns': ['obsTime', 'filterID', 'psfQfPerfect', 'psfFlux', 'psfFluxErr']})
                ps1_raw = Table.read(BytesIO(res.content), format='csv')

                if ps1_raw and len(ps1_raw):
                    cache.save(ps1_raw)
                else:
                    cache.save_empty()
                    ps1_raw = None
            except Exception as e:
                import traceback
                traceback.print_exc()
                log(f"Error: could not download the data - {type(e).__name__}: {e}")
                ps1_raw = None
        else:
            ps1_raw = cache.data

    # Apply quality cut
    ps1 = None
    if ps1_raw and len(ps1_raw):
        qf = np.asarray(ps1_raw['psfQfPerfect'], dtype=float)
        ps1 = ps1_raw[qf > PS1_QF_PERFECT]

        log(f"{len(ps1)} of {len(ps1_raw)} detections have more than "
            f"{100*PS1_QF_PERFECT:.0f}% of the PSF on unmasked pixels")

        # Told what it was, and what that usually means, rather than left as a
        # count of nothing: the archive did answer, and it is worth knowing
        # whether what it sent was rejected for being the wrong star's worth of
        # pixels or for being too bright to have any of its own
        if not len(ps1):
            mag = np.nanmedian(
                -2.5*np.log10(np.asarray(ps1_raw['psfFlux'], dtype=float)) + 8.90)

            log(f"The median detection has {100*np.nanmedian(qf):.1f}%")

            if np.isfinite(mag) and mag < PS1_SATURATION_MAG:
                # The magnitude is fitted to the wings that were left, so it is
                # not to be trusted either - only to be pointed at
                log(f"What flux is left puts the star near {mag:.1f} mag, "
                    f"brighter than the {PS1_SATURATION_MAG:.1f} or so "
                    "Pan-STARRS saturates at: its core is masked, and none of "
                    "these is a measurement of the star")
            else:
                log("The star's light is landing on masked pixels - a bad "
                    "column, a chip edge, or a brighter neighbour")

    if ps1 and len(ps1):
        ps1.sort('obsTime')

        ps1['time'] = Time(ps1['obsTime'], format='mjd')
        ps1['mjd'] = ps1['time'].mjd
        ps1['mag'] = -2.5*np.log10(ps1['psfFlux']) + 8.90 # Janskys to AB?..
        ps1['magerr'] = 2.5/np.log(10)*(ps1['psfFluxErr']/ps1['psfFlux'])

        # Pan-STARRS reports each band on its own scale already, so the bands
        # are split apart rather than converted into one another
        ps1_filters = [[1, 'g'], [2, 'r'], [3, 'i'], [4, 'z'], [5, 'y']]

        # Explicit width, so that a band name is never silently truncated
        ps1['filter'] = np.full(len(ps1), '', dtype='<U2')
        for fid, fn in ps1_filters:
            idx = ps1['filterID'] == fid

            log(f"{fn}: {np.sum(idx)} good points")

            ps1['filter'][idx] = fn
            ps1['mag_' + fn] = np.nan
            ps1['mag_' + fn][idx] = ps1['mag'][idx]

        log_conversion(
            log, 'Pan-STARRS',
            'no conversion applied - every band is published as measured',
            {'colour term': ('none', 'PSF fluxes converted to AB magnitudes only'),
             'zero point': '-2.5*log10(psfFlux) + 8.90'},
            npoints=len(ps1),
            heading=False,
        )

        # Color?..
        ig,ir = np.where(ps1['filterID'] == 1)[0], np.where(ps1['filterID'] == 2)[0]
        mg,mr = [],[]

        for i in ig:
            dist = np.abs(ps1['mjd'][i] - ps1['mjd'][ir])
            if len(dist) and np.min(dist) < 1:
                mg.append(ps1['mag'][i])
                mr.append(ps1['mag'][ir[dist == np.min(dist)]][0])

        # The colour to convert r with: what Pan-STARRS itself saw, where it
        # saw the star in both bands close enough together to mean anything,
        # and the run-wide assumption otherwise
        g_minus_r, g_minus_r_origin = assumed_color(config, 'g_minus_r')

        if len(mg):
            mg,mr = [np.array(_) for _ in (mg,mr)]

            log(f"{len(mg)} quasi-simultaneous measurements")
            log(f"(g - r) = {np.nanmean(mg-mr):.3f} +/- {np.nanstd(mg-mr):.3f}")

            if np.isfinite(np.nanmean(mg - mr)):
                g_minus_r = float(np.nanmean(mg - mr))
                g_minus_r_origin = 'measured here, from quasi-simultaneous pairs'

        # Pan-STARRS observes r about as often as g, and the two together are
        # nearly twice the coverage of either
        ps1['mag_g_from_r'] = np.nan
        idx_r = ps1['filterID'] == 2
        ps1['mag_g_from_r'][idx_r] = r_to_g(ps1['mag'][idx_r], g_minus_r)

        if np.sum(idx_r):
            log_conversion(
                log, 'Pan-STARRS',
                R_TO_G_FORMULA,
                {'(g - r)': (g_minus_r, g_minus_r_origin)},
                npoints=int(np.sum(idx_r)),
                note='the g measurements are untouched; this is only for the '
                     'r points, so that they reach the combined light curve',
                heading=False,
            )

        # Reported here rather than beside the conversion above, so that the
        # converted band can be counted along with the measured ones
        log_bands(log, 'Pan-STARRS', [
            {'label': fn, 'kind': 'native',
             'npoints': int(np.sum(ps1['filterID'] == fid)),
             'note': 'warp photometry, as reported'}
            for fid, fn in ps1_filters
        ] + [
            {'label': 'g (from r)', 'kind': 'derived',
             'npoints': int(np.sum(idx_r)),
             'note': 'r on the common g scale'},
        ], heading=False)

        # Time cannot be serialized to VOTable
        ps1[[_ for _ in ps1.columns if _ != 'time']].write(os.path.join(basepath, 'ps1.vot'), format='votable', overwrite=True)
        ps1[[_ for _ in ps1.columns if _ != 'time']].write(os.path.join(basepath, 'ps1.txt'), format='ascii.commented_header', overwrite=True)
        log("Pan-STARRS DR2 warp photometry written to file:ps1.vot")
        log("Pan-STARRS DR2 warp photometry written to file:ps1.txt")

        _plot_epoch_photometry(
            ps1, PS1_COLOURS, os.path.join(basepath, 'ps1.png'),
            f"{config['target_name']} - Pan-STARRS DR2 warp photometry",
            show=show)
        log("Pan-STARRS DR2 warp lightcurve written to file:ps1.png")

    elif ps1_raw and len(ps1_raw):
        log("Warning: No Pan-STARRS DR2 warp photometry survives the quality cut")
    else:
        log("Warning: No Pan-STARRS DR2 warp data found")

    # Gaia DR3 epoch photometry
    log("\n---- Gaia DR3 epoch photometry ----\n")

    cache_name = f"gaiadr3_epphot_{ra:.4f}_{dec:.4f}.vot"

    with cached_votable_query(cache_name, basepath, log, 'Gaia DR3 epoch photometry',
                              refresh=refresh_cache) as cache:
        if not cache.hit:
            try:
                # Published for the sources Gaia flags as variable, so most
                # targets have none of it
                epphot = cds.vizier_cat(ra, dec, GAIA_EPPHOT_SR, 'I/355/epphot',
                                        augment_bands=False, log=log)
                if epphot is not None:
                    cache.save(epphot)
                else:
                    cache.save_empty()
                    epphot = None
            except Exception as e:
                import traceback
                traceback.print_exc()
                log(f"Error: could not download the data - {type(e).__name__}: {e}")
                epphot = None
        else:
            epphot = cache.data

    if epphot and len(epphot):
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

        # Gaia gives one row per transit, carrying a time and a magnitude for
        # each band at once. Unpacked here into one row per measurement, the way
        # every other source is stored.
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

        gaia = Table({
            'mjd': np.concatenate(mjd),
            'mag': np.concatenate(mag),
            'magerr': np.concatenate(magerr),
            'filter': np.concatenate(filt),
            'TransitID': np.concatenate(transit),
        })
        gaia.sort('mjd')

        if len(gaia):
            log_conversion(
                log, 'Gaia DR3',
                'no conversion applied - each band is published as measured',
                {'colour term': ('none', 'G, BP and RP are already on the Gaia scale'),
                 'magnitude error': '2.5/ln(10) * e_F/F, as Gaia quotes fluxes'},
                npoints=len(gaia),
                heading=False,
            )

            # G onto g for the combined light curve. G rather than BP, which
            # sits nearer g and would need the smaller correction: G is the
            # better measured of the two and its relation the better determined.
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
                    log, 'Gaia DR3',
                    GAIA_G_TO_G_FORMULA,
                    {'(BP - RP)': (bp_minus_rp, bp_minus_rp_origin),
                     'scatter of the relation': GAIA_G_TO_G_SIGMA,
                     'valid for': f"{lo} < BP - RP < {hi}"},
                    npoints=n_G,
                    note='Gaia EDR3 documentation, Table 5.6; the colour is '
                         'assumed constant and the native bands are kept',
                    heading=False,
                )

            log_bands(log, 'Gaia DR3', [
                {'label': band, 'kind': 'native',
                 'npoints': int(np.sum(gaia['filter'] == band)),
                 'note': 'per-transit photometry, as reported'}
                for band, *_ in GAIA_EPPHOT_BANDS
            ] + [
                {'label': 'g (conv.)', 'kind': 'derived', 'npoints': n_G,
                 'note': 'G on the common g scale'},
            ], heading=False)

            gaia.write(os.path.join(basepath, 'gaia.vot'), format='votable', overwrite=True)
            gaia.write(os.path.join(basepath, 'gaia.txt'), format='ascii.commented_header', overwrite=True)
            log("Gaia DR3 epoch photometry written to file:gaia.vot")
            log("Gaia DR3 epoch photometry written to file:gaia.txt")

            _plot_epoch_photometry(
                gaia, GAIA_COLOURS, os.path.join(basepath, 'gaia.png'),
                f"{config['target_name']} - Gaia DR3 epoch photometry",
                show=show)
            log("Gaia DR3 epoch photometry lightcurve written to file:gaia.png")
        else:
            log("Warning: No usable Gaia DR3 epoch photometry")

    else:
        log("Warning: No Gaia DR3 epoch photometry found - it is published "
            "only for the sources Gaia treats as variable")


# Register lightcurve-only sources (no processing function)
# These sources have data files but no automated acquisition
from .. import surveys

surveys.register_lightcurve_source(
    source_id='ps1',
    name='Pan-STARRS',
    short_name='Pan-STARRS',
    votable_file='ps1.vot',
    about=(
        "Pan-STARRS DR2, the deepest wide-field optical catalogue of the "
        "northern sky, in grizy. Fetched by the target info step rather "
        "than by one of its own."),
    about_links=[
        ('Pan-STARRS', 'https://outerspace.stsci.edu/spaces/PANSTARRS/overview'),
        ('Catalogs at MAST', 'https://catalogs.mast.stsci.edu/panstarrs/'),
    ],
    acknowledgement=(
        "The Pan-STARRS1 Surveys (PS1) and the PS1 public science archive "
        "have been made possible through contributions by the Institute for "
        "Astronomy, the University of Hawaii, the Pan-STARRS Project "
        "Office, the Max-Planck Society and its participating institutes, "
        "the Max Planck Institute for Astronomy, Heidelberg and the Max "
        "Planck Institute for Extraterrestrial Physics, Garching, The Johns "
        "Hopkins University, Durham University, the University of "
        "Edinburgh, the Queen's University Belfast, the Harvard-Smithsonian "
        "Center for Astrophysics, the Las Cumbres Observatory Global "
        "Telescope Network Incorporated, the National Central University of "
        "Taiwan, the Space Telescope Science Institute, the National "
        "Aeronautics and Space Administration under Grant No. NNX08AR22G "
        "issued through the Planetary Science Division of the NASA Science "
        "Mission Directorate, the National Science Foundation Grant No. "
        "AST-1238877, the University of Maryland, Eotvos Lorand University "
        "(ELTE), the Los Alamos National Laboratory, and the Gordon and "
        "Betty Moore Foundation."),
    lc_bands=[
        surveys.band(fn, 'mag_' + fn, 'magerr', surveys.BAND_NATIVE,
                     filter_column='filter', filter_value=fn, color=color,
                     note='Pan-STARRS DR2 warp photometry, as reported',
                     # g is the scale the combined curve is drawn on, so it
                     # goes there as measured
                     combined=(fn == 'g'))
        for fn, color in PS1_COLOURS
    ] + [
        surveys.band('g (from r)', 'mag_g_from_r', 'magerr', surveys.BAND_DERIVED,
                     filter_column='filter', filter_value='r', color='#98df8a',
                     note='r moved onto g by the colour Pan-STARRS measured '
                          'for this star',
                     combined=True),
    ],
    lc_mag_column='mag_g',
    lc_err_column='magerr',
    lc_filter_column='filter',
    lc_color='#2ca02c',
    lc_mode='magnitude',
    lc_short=True,
)

surveys.register_lightcurve_source(
    source_id='gaia',
    name='Gaia DR3',
    short_name='Gaia',
    votable_file='gaia.vot',
    about=(
        "Gaia DR3 - astrometry, three-band photometry and per-transit "
        "measurements for nearly two billion sources, and the parallax most "
        "distances here rest on. Fetched by the target info step."),
    about_links=[
        ('Gaia DR3', 'https://www.cosmos.esa.int/web/gaia/dr3'),
        ('Gaia archive', 'https://gea.esac.esa.int/archive/'),
    ],
    acknowledgement=(
        "This work presents results from the European Space Agency (ESA) "
        "space mission Gaia. Gaia data are being processed by the Gaia Data "
        "Processing and Analysis Consortium (DPAC). Funding for the DPAC is "
        "provided by national institutions, in particular the institutions "
        "participating in the Gaia MultiLateral Agreement (MLA). The Gaia "
        "mission website is https://www.cosmos.esa.int/gaia. The Gaia "
        "archive website is https://archives.esac.esa.int/gaia."),
    lc_bands=[
        surveys.band(band, 'mag', 'magerr', surveys.BAND_NATIVE,
                     filter_column='filter', filter_value=band, color=color,
                     note='Gaia DR3 per-transit photometry, as reported')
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
)
