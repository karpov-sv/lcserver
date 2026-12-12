"""Kolonica Observatory lightcurve acquisition module.

Acquires the photometric time series the Slovak Virtual Observatory publishes
from the Kolonica Observatory in north-eastern Slovakia: two small telescopes
watching some thirty fields around eclipsing binaries between 2019 and 2021,
mostly north of +30 deg - ZIGA, a 51 cm reflector with Johnson-Cousins BVRI,
and Alica, a 15 cm one with SDSS g'r'i'. Every star measured in those fields
has a light curve, not only the binaries they were chosen for.
"""

import os

import numpy as np
import pyvo as vo

from astropy.table import Table
from astropy.time import Time

# STDPipe
from stdpipe import plots

from .. import surveys
from ..surveys import survey_source, get_output_files
from .utils import (SourceError, cleanup_paths, cached_votable_query,
                    log_bands, log_conversion, plot_with_errors,
                    assumed_color, v_to_g, b_to_g, rc_to_g, r_to_g,
                    V_TO_G_FORMULA, B_TO_G_FORMULA, RC_TO_G_FORMULA,
                    R_TO_G_FORMULA)


KOLONICA_TAP_URL = 'https://skvo.science.upjs.sk/tap'

# The stars are placed by their Gaia DR3 positions, so a few arcsec is room
# enough for the proper motion of all but the nearest of them
KOLONICA_SR = 3.0

# The bands as the service names them, and as they are called here
KOLONICA_BANDS = {'B': 'B', 'V': 'V', 'R': 'R', 'I': 'I',
                  'g_sdss': 'g', 'r_sdss': 'r', 'i_sdss': 'i'}

KOLONICA_BAND_COLORS = {'B': '#1f77b4', 'V': '#2ca02c', 'R': '#d62728',
                        'I': '#8c564b', 'g': '#17becf', 'r': '#ff7f0e',
                        'i': '#9467bd'}

KOLONICA_BAND_NOTES = {
    'B': 'Johnson B, from ZIGA',
    'V': 'Johnson V, from ZIGA',
    'R': 'Cousins R, from ZIGA',
    'I': 'Cousins I, from ZIGA',
    'g': "SDSS g', from Alica",
    'r': "SDSS r', from Alica",
    'i': "SDSS i', from Alica",
}

# What stands for a magnitude that could not be measured
KOLONICA_MISSING = 99.0

# The comparison stars of each point, a list of Gaia ids, are left behind:
# the table would not write as a VOTable with them, and nothing reads them
KOLONICA_QUERY = """
SELECT o.object_id, o.ra, o.dec, o.gaia_name, o.simbad_name, o.vsx_name,
       l.dateobs, l.magnitude, l.mag_err, l.passband, l.mag_diff,
       l.mag_diff_err, l.quality, l.image_filename
FROM upjs_ts.objects AS o
JOIN upjs_ts.lightcurves AS l ON l.object_id = o.object_id
WHERE 1 = CONTAINS(POINT('ICRS', o.ra, o.dec),
                   CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {sr:.6f}))
"""


@survey_source(
    name='Kolonica Observatory',
    short_name='Kolonica',
    state_acquiring='acquiring Kolonica lightcurve',
    state_acquired='Kolonica lightcurve acquired',
    log_file='kolonica.log',
    output_files=['kolonica.log', 'kolonica_lc.png', 'kolonica.vot', 'kolonica.txt'],
    button_text='Get Kolonica lightcurve',
    form_fields={
        'kolonica_sr': {
            'type': 'float',
            'label': 'Search radius, arcsec',
            'initial': KOLONICA_SR,
            'required': False,
        },
    },
    help_text='Fields around northern eclipsing binaries, 2019-2021',
    order=62,
    about=(
        "Two small telescopes of the Kolonica Observatory in Slovakia, "
        "watching some thirty fields around eclipsing binaries, mostly in "
        "the northern sky, in BVRI and g'r'i' between 2019 and 2021; "
        "published by the Slovak Virtual Observatory."),
    about_links=[
        ('SKVO', 'https://skvo.science.upjs.sk/'),
    ],
    # Lightcurve metadata
    votable_file='kolonica.vot',
    lc_bands=[
        surveys.band(label, 'mag', 'magerr', surveys.BAND_NATIVE,
                     filter_column='filter', filter_value=label,
                     color=KOLONICA_BAND_COLORS[label],
                     note=KOLONICA_BAND_NOTES[label])
        for label in KOLONICA_BANDS.values()
    ] + [
        surveys.band('g (conv.)', 'mag_g', 'magerr', surveys.BAND_DERIVED,
                     color='#aec7e8',
                     note="B, V, R, g' and r' put on the common g scale using "
                          'an assumed g - r',
                     combined=True),
    ],
    lc_mag_column='mag_g',
    lc_err_column='magerr',
    lc_filter_column='filter',
    lc_color='#2ca02c',
    lc_mode='magnitude',
    lc_short=True,
    # Template metadata
    template_layout='simple',
    requires_coordinates=True,
)
def target_kolonica(config, basepath=None, verbose=True, show=False):
    """Acquire the Kolonica Observatory lightcurve."""
    # Simple wrapper around print for logging in verbose mode only
    log = (verbose if callable(verbose) else print) if verbose else lambda *args, **kwargs: None

    # Read, not consumed: a chain must refresh every step it runs, so the flag
    # is cleared once the whole run finishes rather than by the first source
    refresh_cache = bool(config.get('refresh_cache', False))

    cleanup_paths(get_output_files('kolonica'), basepath=basepath)

    ra = config.get('target_ra')
    dec = config.get('target_dec')

    if ra is None or dec is None:
        raise RuntimeError("Cannot operate without target coordinates")

    try:
        sr = float(config.get('kolonica_sr') or KOLONICA_SR)
    except (TypeError, ValueError):
        sr = KOLONICA_SR

    if not np.isfinite(sr) or sr <= 0:
        sr = KOLONICA_SR

    cache_name = f"kolonica_{ra:.4f}_{dec:.4f}_{sr:.1f}.vot"

    with cached_votable_query(cache_name, basepath, log, 'Kolonica Observatory',
                              refresh=refresh_cache) as cache:
        if not cache.hit:
            log(f"Querying the SKVO TAP service within {sr:.1f} arcsec "
                f"of RA={ra:.4f}, Dec={dec:.4f}")

            try:
                service = vo.dal.TAPService(KOLONICA_TAP_URL)
                table = service.run_sync(
                    KOLONICA_QUERY.format(ra=ra, dec=dec, sr=sr/3600.0),
                    maxrec=1000000).to_table()
            except Exception as e:
                raise SourceError('could not query the SKVO TAP service - '
                                  f'{type(e).__name__}: {e}')

            if not len(table):
                cache.save_empty()
                log("Warning: No Kolonica data found")
                return

            cache.save(table)

        table = cache.data

    # Nothing here, and cached as nothing - the helper has said so already
    if table is None:
        return

    # A neighbour inside the cone is somebody else's light curve: the star
    # nearest the target is kept, and the others are only named
    objects = Table(np.unique(table[['object_id', 'ra', 'dec']]))
    dra = ((objects['ra'] - ra + 180) % 360 - 180)*np.cos(np.deg2rad(dec))
    objects['dist'] = np.hypot(dra, objects['dec'] - dec)*3600
    objects.sort('dist')

    star = objects[0]
    if len(objects) > 1:
        log("Other stars within the radius, left out: "
            + ', '.join(f"{_['object_id']} at {_['dist']:.1f} arcsec" for _ in objects[1:]))

    table = table[table['object_id'] == star['object_id']]

    names = [str(table[_][0]) for _ in ('simbad_name', 'vsx_name', 'gaia_name')
             if not np.ma.is_masked(table[_][0]) and str(table[_][0]).strip()]
    log(f"Kolonica star {star['object_id']} at {star['dist']:.1f} arcsec"
        + (f": {', '.join(names)}" if names else ''))

    out = Table()
    # The times are UTC, given with no time zone
    out['mjd'] = Time(np.char.strip(np.asarray(table['dateobs'], dtype=str)),
                      format='isot', scale='utc').mjd
    out['mag'] = np.ma.filled(np.ma.asarray(table['magnitude'], dtype=float), np.nan)
    out['magerr'] = np.ma.filled(np.ma.asarray(table['mag_err'], dtype=float), np.nan)
    out['filter'] = [KOLONICA_BANDS.get(str(_), str(_)) for _ in table['passband']]
    out['mag_diff'] = np.ma.filled(np.ma.asarray(table['mag_diff'], dtype=float), np.nan)
    out['mag_diff_err'] = np.ma.filled(np.ma.asarray(table['mag_diff_err'], dtype=float), np.nan)
    out['image'] = np.asarray(table['image_filename'], dtype=str)

    log(f"{len(out)} original data points")

    idx = np.isfinite(out['mag']) & (out['mag'] < KOLONICA_MISSING)
    idx &= np.isfinite(out['magerr']) & (out['magerr'] > 0)

    if not np.all(idx):
        log(f"Dropping {int(np.sum(~idx))} points with no usable magnitude")
        out = out[idx]

    if not len(out):
        log("Warning: No usable Kolonica measurements")
        return

    out.sort('mjd')

    bands = [_ for _ in KOLONICA_BANDS.values() if np.any(out['filter'] == _)]

    log_conversion(
        log, 'Kolonica',
        'no band conversion applied - each is published as measured',
        {'calibration': ('against comparison stars', 'chosen from Gaia DR3 in each field'),
         'errors': ('as published', "mostly the calibration's own uncertainty, "
                    "much the same for every point in a band - several times "
                    "the scatter from point to point on a star brighter than "
                    "13th, whose photon noise is mag_diff_err")},
        npoints=len(out),
    )

    # The common g scale: the Johnson-Cousins bands by their relations, the
    # SDSS ones as g itself and r by the assumed colour. i would need a second
    # colour and is left out.
    g_minus_r, g_minus_r_origin = assumed_color(config, 'g_minus_r')

    out['mag_g'] = np.nan

    for fname, convert, formula in [('V', v_to_g, V_TO_G_FORMULA),
                                    ('B', b_to_g, B_TO_G_FORMULA),
                                    ('R', rc_to_g, RC_TO_G_FORMULA),
                                    ('g', lambda mag, color: mag, 'g = g'),
                                    ('r', r_to_g, R_TO_G_FORMULA)]:
        idx = out['filter'] == fname

        if not np.any(idx):
            continue

        out['mag_g'][idx] = convert(np.asarray(out['mag'][idx], dtype=float), g_minus_r)

        if fname != 'g':
            log_conversion(
                log, 'Kolonica', formula,
                {'(g - r)': (g_minus_r, g_minus_r_origin)},
                npoints=int(np.sum(idx)),
                note='the colour is assumed constant over the whole light curve',
            )

    log_bands(log, 'Kolonica', [
        {'label': fname, 'kind': 'native',
         'npoints': int(np.sum(out['filter'] == fname)),
         'note': KOLONICA_BAND_NOTES.get(fname, 'as reported')}
        for fname in bands
    ] + [
        {'label': 'g (conv.)', 'kind': 'derived',
         'npoints': int(np.sum(np.isfinite(out['mag_g']))),
         'note': "B, V, R, g' and r' on the common g scale"},
    ])

    time = Time(out['mjd'], format='mjd')

    with plots.figure_saver(os.path.join(basepath, 'kolonica_lc.png'),
                            figsize=(12, 4), show=show) as fig:
        ax = fig.add_subplot(1, 1, 1)

        for fname in bands:
            idx = out['filter'] == fname

            plot_with_errors(ax, time[idx].datetime, out['mag'][idx], out['magerr'][idx],
                             color=KOLONICA_BAND_COLORS.get(fname), label=fname, ms=2)

        ax.invert_yaxis()
        ax.grid(alpha=0.2)

        if len(bands) > 1:
            ax.legend()

        ax.set_ylabel('Magnitude')
        ax.set_xlabel('Time')
        ax.set_title(f"{config['target_name']} - Kolonica Observatory")

    log("Kolonica lightcurve plot saved to file:kolonica_lc.png")

    out.write(os.path.join(basepath, 'kolonica.vot'), format='votable', overwrite=True)
    out.write(os.path.join(basepath, 'kolonica.txt'),
              format='ascii.commented_header', overwrite=True)
    log("Kolonica data written to file:kolonica.vot")
    log("Kolonica data written to file:kolonica.txt")
