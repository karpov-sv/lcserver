"""Forced photometry on archival survey images found with CATCH.

CATCH, the Comet-Asteroid Telescopic Catalog Hub of the PDS Small Bodies Node,
indexes the images of the near-Earth-object surveys archived with the PDS and
of a few others, and answers which of them cover a fixed position on the sky.
Several of them have no light curves of their own published anywhere, and
some reach back before Pan-STARRS and ZTF:

    LONEOS      2003-2008 in CATCH  unfiltered, V ~ 18-19, 2.5"/px
    NEAT        1996-1998, 2001-03  unfiltered, V ~ 19-20, 1.0-1.4"/px
    Spacewatch  2003-2016           mostly OG-515, ~20
    Catalina    2019-              unfiltered, from the NEO survey itself
    ATLAS       2015-              c and o, individual reduced images
    PS1 DR2     2009-2015           g, r, i, z, y single-exposure warps
    SkyMapper   2014-2021 (DR4)     u, v, g, r, i, z, southern sky

The NEO surveys observe mostly near the ecliptic, so their coverage of a
given star ranges from none to thousands of images.

For each image a cutout around the target is fetched from the archive, stars
are detected and measured with STDPipe, and the zero point is fitted against
Gaia DR3 synthetic photometry (all-sky, G < 17.65) with a colour term; the
target is then measured at its catalogue position with the same aperture, and
put on the reference band at its own catalogue colour. Below S/N 3 an upper
limit is kept instead of a magnitude. Unfiltered surveys are calibrated onto
r with a (g - r) colour term, which absorbs most but not all of the difference
between their broad response and r: for very red or emission-line objects
expect systematics of a few tenths of a magnitude. Crowded fields blend
neighbours into the aperture, which is one FWHM in radius.

Manual, as it may fetch and measure hundreds of images; cutouts and
measurements are cached, so a run that stops on the time limit continues
where it stopped.
"""

import os, re
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from scipy.ndimage import binary_dilation
import numpy as np

from astropy import log as astropy_log
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.table import Table
from astropy.time import Time
from astropy.coordinates import SkyCoord
import astropy.units as u

# STDPipe
from stdpipe import plots, photometry, pipeline, catalogs

from .. import surveys
from ..surveys import survey_source, get_output_files
from .utils import (SourceError, cleanup_paths, cached_votable_query,
                    log_bands, log_conversion, plot_with_errors,
                    assumed_color, r_to_g, R_TO_G_FORMULA)


CATCH_URL = 'https://catch-api.astro.umd.edu/fixed'
CATCH_TIMEOUT = 300
CUTOUT_TIMEOUT = 60
# Cutout size asked for: the archives' defaults (PS1 3', Catalina, Spacewatch and
# SkyMapper 5') hold too few G < 17.65 calibrators away from the Galactic plane.
# PS1 warps are 0.25"/px, so they get less to stay near 8 MB.
CUTOUT_ARCMIN = 10.0
CUTOUT_ARCMIN_PS1 = 6.0
CUTOUT_TAG = 'c10'                      # in cache names, so that cutouts of another size are not reused
MEASURE_VERSION = 3                     # in the measurement cache key; raise it when _measure_image changes
# Consecutive failures after which a cutout host is skipped for the rest of the run
CATCH_HOST_FAILS = 3

# How long one run may spend measuring, in seconds - well inside the Celery
# limit; whatever is left is picked up by the next run from the cache
CATCH_TIME_BUDGET = 1500

# The archives as CATCH names them, gathered into the families shown here
CATCH_FAMILIES = {
    'loneos': 'LONEOS',
    'neat_maui_geodss': 'NEAT', 'neat_palomar_tricam': 'NEAT',
    'spacewatch': 'Spacewatch',
    'catalina_bigelow': 'Catalina', 'catalina_lemmon': 'Catalina', 'catalina_bokneosurvey': 'Catalina',
    'atlas_haleakela': 'ATLAS', 'atlas_mauna_loa': 'ATLAS', 'atlas_rio_hurtado': 'ATLAS', 'atlas_sutherland': 'ATLAS',
    'ps1dr2': 'PS1',
    'skymapper_dr4': 'SkyMapper',
}

# Filter names as the archives give them -> the short name used here
FILTER_NAMES = {
    None: 'clear', '': 'clear', 'None': 'clear', 'NONE': 'clear', 'none': 'clear', 'clear': 'clear', 'Clear': 'clear',
    'Schott OG-515': 'OG515', 'OG-515': 'OG515',
    'gp1': 'g', 'rp1': 'r', 'ip1': 'i', 'zp1': 'z', 'yp1': 'y',
}

# (family, filter) -> (reference band, colour for the colour term), on the
# Gaia DR3 synthetic photometry (I/360). Anything not listed is not measured.
GR, RI, IZ, ZY, UG = ('gmag', 'rmag'), ('rmag', 'imag'), ('imag', 'zmag'), ('zmag', 'ymag'), ('umag', 'gmag')
CALIBRATION = {
    ('LONEOS', 'clear'): ('rmag', GR),
    ('NEAT', 'clear'): ('rmag', GR),
    ('Catalina', 'clear'): ('rmag', GR),
    ('Spacewatch', 'OG515'): ('rmag', GR),
    ('Spacewatch', 'clear'): ('rmag', GR),
    ('ATLAS', 'c'): ('gmag', GR),
    ('ATLAS', 'o'): ('rmag', RI),
    ('PS1', 'g'): ('gmag', GR), ('PS1', 'r'): ('rmag', GR), ('PS1', 'i'): ('imag', RI),
    ('PS1', 'z'): ('zmag', IZ), ('PS1', 'y'): ('ymag', ZY),
    ('SkyMapper', 'u'): ('umag', UG), ('SkyMapper', 'v'): ('umag', UG),
    ('SkyMapper', 'g'): ('gmag', GR), ('SkyMapper', 'r'): ('rmag', GR),
    ('SkyMapper', 'i'): ('imag', RI), ('SkyMapper', 'z'): ('zmag', IZ),
}

# The bands the viewer offers: one per family and filter, as measured
BAND_COLORS = {
    'LONEOS clear': '#8c564b', 'NEAT clear': '#e377c2', 'Catalina clear': '#17becf',
    'Spacewatch OG515': '#bcbd22', 'Spacewatch clear': '#dbdb8d',
    'ATLAS c': '#1f77b4', 'ATLAS o': '#ff7f0e',
    'PS1 g': '#2ca02c', 'PS1 r': '#d62728', 'PS1 i': '#9467bd', 'PS1 z': '#7f7f7f', 'PS1 y': '#c49c94',
    'SkyMapper u': '#9edae5', 'SkyMapper v': '#c5b0d5', 'SkyMapper g': '#98df8a', 'SkyMapper r': '#ff9896',
    'SkyMapper i': '#aec7e8', 'SkyMapper z': '#c7c7c7',
}
REF_LABEL = {'gmag': 'g', 'rmag': 'r', 'imag': 'i', 'zmag': 'z', 'ymag': 'y', 'umag': 'u'}

# Below this signal to noise the target gets an upper limit instead of a magnitude
CATCH_MIN_SNR = 3.0
CATCH_MAX_ZP_SCATTER = 0.25             # mag; above it the calibration of the image is not trusted


def _band_entries():
    out = []
    for (fam, filt), (ref, col) in CALIBRATION.items():
        label = f'{fam} {filt}'
        out.append(surveys.band(label, 'mag', 'magerr', surveys.BAND_CALIBRATED,
                                filter_column='band', filter_value=label,
                                color=BAND_COLORS.get(label),
                                note=f'forced photometry, calibrated onto Gaia DR3 synthetic '
                                     f'{REF_LABEL[ref]} with a ({REF_LABEL[col[0]]} - {REF_LABEL[col[1]]}) colour term'))
    out.append(surveys.band('g (conv.)', 'mag_g', 'magerr', surveys.BAND_DERIVED,
                            color='#7f7f7f',
                            note='the g- and r-calibrated bands on the common g scale '
                                 '(r through an assumed g - r)',
                            combined=True))
    return out


@survey_source(
    name='Archival survey images (CATCH)',
    short_name='CATCH',
    state_acquiring='measuring archival survey images',
    state_acquired='archival survey images measured',
    log_file='catch.log',
    output_files=['catch.log', 'catch_lc.png', 'catch.vot', 'catch.txt', 'catch_images.txt'],
    button_text='Measure archival survey images',
    form_fields={
        'catch_max_images': {
            'type': 'float',
            'label': 'Images per survey, at most',
            'initial': 200,
            'required': False,
        },
    },
    help_text='Forced photometry on archival NEO-survey, PS1 and SkyMapper images found with CATCH',
    order=93,
    about=(
        "Images of the near-Earth-object surveys archived with NASA's Planetary "
        "Data System - LONEOS, NEAT, Spacewatch, Catalina, ATLAS - and of "
        "Pan-STARRS1 and SkyMapper, found with the CATCH service and measured "
        "here, for epochs that have no published light curve."),
    about_links=[
        ('CATCH', 'https://catch.astro.umd.edu/'),
        ('PDS SBN survey archives', 'https://sbn.psi.edu/pds/archive/surveys.html'),
    ],
    votable_file='catch.vot',
    lc_bands=_band_entries(),
    lc_mag_column='mag',
    lc_err_column='magerr',
    lc_filter_column='band',
    lc_color='#8c564b',
    lc_mode='magnitude',
    lc_short=True,
    template_layout='simple',
    requires_coordinates=True,
    manual=True,
)
def target_catch(config, basepath=None, verbose=True, show=False):
    """Forced photometry of the target on archival survey images found with CATCH."""
    log = (verbose if callable(verbose) else print) if verbose else lambda *args, **kwargs: None
    refresh_cache = bool(config.get('refresh_cache', False))
    cleanup_paths(get_output_files('catch'), basepath=basepath)

    ra, dec = config.get('target_ra'), config.get('target_dec')
    if ra is None or dec is None:
        raise RuntimeError("Coordinates required for the CATCH search")
    max_images = int(config.get('catch_max_images') or 200)

    # 1. Which images cover the position
    cache_name = f"catch_{ra:.4f}_{dec:.4f}.vot"
    with cached_votable_query(cache_name, basepath, log, 'CATCH', refresh=refresh_cache) as cache:
        if not cache.hit:
            try:
                r = requests.get(CATCH_URL, params={'ra': ra, 'dec': dec, 'radius': 0,
                                                    'intersection_type': 'ImageIntersectsArea'},
                                 timeout=CATCH_TIMEOUT)
                r.raise_for_status()
                rows = r.json().get('data', [])
            except Exception as e:
                raise SourceError(f"could not query CATCH - {type(e).__name__}: {e}")
            if not rows:
                cache.save_empty()
                log("No archival images cover the target")
                return
            keys = ('source', 'filter', 'mjd_start', 'mjd_stop', 'exposure', 'maglimit', 'product_id', 'cutout_url', 'archive_url')
            cache.save(Table(rows=[[str(row.get(k)) if k in ('source', 'filter', 'product_id', 'cutout_url', 'archive_url')
                                    else (np.nan if row.get(k) is None else float(row.get(k))) for k in keys] for row in rows],
                             names=keys))
        images = cache.data
    if images is None:
        return

    images['family'] = [CATCH_FAMILIES.get(s, s) for s in images['source']]
    images['filt'] = [FILTER_NAMES.get(f, f) for f in images['filter']]
    images['mjd'] = 0.5 * (np.asarray(images['mjd_start'], float) + np.asarray(images['mjd_stop'], float))
    images.sort('mjd')

    log(f"\n---- Coverage ----\n")
    log(f"{len(images)} images cover the target:")
    for fam in sorted(set(images['family'])):
        k = images['family'] == fam
        t = Time(images['mjd'][k], format='mjd')
        filts = ', '.join(f'{f} {int(np.sum(images["filt"][k] == f))}' for f in sorted(set(images['filt'][k])))
        log(f"  {fam:10s} {k.sum():5d} images on {len(np.unique(np.floor(images['mjd'][k]))):4d} nights, "
            f"{t.min().iso[:10]} - {t.max().iso[:10]} ({filts})")
    images.write(os.path.join(basepath, 'catch_images.txt'), format='ascii.commented_header', overwrite=True)

    # 2. Which of them to measure: the calibratable ones, at most max_images per
    # family, spread evenly in time
    measurable = np.array([(f, b) in CALIBRATION for f, b in zip(images['family'], images['filt'])])
    chosen = []
    for fam in sorted(set(images['family'][measurable])):
        idx = np.where(measurable & (images['family'] == fam))[0]
        if len(idx) > max_images:
            idx = idx[np.unique(np.round(np.linspace(0, len(idx) - 1, max_images)).astype(int))]
            log(f"  {fam}: {max_images} of {np.sum(measurable & (images['family'] == fam))} images selected, evenly in time")
        chosen.extend(idx)
    chosen = sorted(chosen)
    if not chosen:
        log("None of the covering images is from a survey and filter measured here")
        return

    # 3. Reference stars and the target's colours, once
    sr = 0.15
    try:
        cat = catalogs.get_cat_vizier(ra, dec, sr, 'gaiadr3syn', verbose=False)
    except Exception as e:
        raise SourceError(f"could not get Gaia DR3 synthetic photometry - {type(e).__name__}: {e}")
    if cat is None or len(cat) < 5:
        raise SourceError("too few Gaia DR3 synthetic-photometry stars around the target to calibrate on")
    cc = SkyCoord(cat['RAJ2000'], cat['DEJ2000'], unit='deg')
    target = SkyCoord(ra, dec, unit='deg')
    d = cc.separation(target).arcsec
    it = int(np.argmin(d)) if np.min(d) < 1.5 else None
    def target_colour(col):
        if it is None: return 0.0, 'none - the target has no Gaia synthetic photometry'
        v = float(cat[col[0]][it]) - float(cat[col[1]][it])
        return (v, 'Gaia DR3 synthetic photometry of the target') if np.isfinite(v) else (0.0, 'none - not in Gaia synthetic photometry')
    log(f"\n{len(cat)} Gaia DR3 synthetic-photometry stars within {sr*60:.0f}' to calibrate on; "
        + ("the target is among them" if it is not None else "the target is not among them, so no colour term is applied to it"))

    # 4. Fetch cutouts (cached) and measure (cached per image)
    imgdir = os.path.join(basepath, 'cache', 'catch')
    os.makedirs(imgdir, exist_ok=True)
    measured_path = os.path.join(imgdir, 'measured.json')
    measured = {}
    if os.path.exists(measured_path) and not refresh_cache:
        try: measured = json.load(open(measured_path))
        except Exception: measured = {}

    # The archives serve cutouts from different hosts, and one of them may be down
    # while the others answer in a second or two (the UMD host serving ATLAS and
    # NEAT has answered 502 after two minutes). A host that fails CATCH_HOST_FAILS
    # times in a row is given up on for this run; its images are left for the next.
    host_fails, dead_hosts, last_err = {}, set(), {}
    mkey = lambda i: f"{images['product_id'][i]}|{CUTOUT_TAG}|{MEASURE_VERSION}"
    def host_of(i):
        return str(images['cutout_url'][i]).split('/')[2]
    def fetch(i):
        row = images[i]
        fn = os.path.join(imgdir, f"{row['source']}_{os.path.basename(str(row['product_id']))}_{CUTOUT_TAG}.fits")
        if os.path.exists(fn) and os.path.getsize(fn) > 2880: return fn
        host = host_of(i)
        for attempt in range(2):
            if host in dead_hosts or time.time() - t0 > CATCH_TIME_BUDGET:
                return None
            try:
                r = requests.get(_cutout_url(str(row['cutout_url'])), timeout=CUTOUT_TIMEOUT)
                if r.status_code == 200 and r.content[:6] == b'SIMPLE':
                    with open(fn, 'wb') as f: f.write(r.content)
                    host_fails[host] = 0
                    return fn
                last_err[host] = f"HTTP {r.status_code}"
                if 400 <= r.status_code < 500 and r.status_code != 429:
                    return None                       # the image is not there; retrying will not help
            except Exception as e:
                last_err[host] = type(e).__name__
            time.sleep(2 if attempt == 0 else 5)
        host_fails[host] = host_fails.get(host, 0) + 1
        if host_fails[host] >= CATCH_HOST_FAILS:
            dead_hosts.add(host)
        return None

    todo = [i for i in chosen if mkey(i) not in measured]
    log(f"\n{len(chosen)} images to use, {len(chosen) - len(todo)} measured before; fetching and measuring {len(todo)}")
    # Images are measured as they arrive, so that a slow host does not use up the
    # time that the images already fetched could have been measured in
    t0 = time.time()
    nfetched = nfail = nmeas = 0
    with ThreadPoolExecutor(4) as ex:
        futures = {ex.submit(fetch, i): i for i in todo}
        for fut in as_completed(futures):
            i = futures[fut]; fn = fut.result()
            if fn is None:
                nfail += 1; continue
            nfetched += 1
            if time.time() - t0 > CATCH_TIME_BUDGET:
                continue
            fam, filt = str(images['family'][i]), str(images['filt'][i])
            ref, col = CALIBRATION[(fam, filt)]
            tcol, _ = target_colour(col)
            try:
                res = _measure_image(fn, cat, ref, col, ra, dec, tcol)
            except Exception as e:
                res = {'error': f'{type(e).__name__}: {e}'}
            measured[mkey(i)] = res; nmeas += 1
    json.dump(measured, open(measured_path, 'w'))
    log(f"  {nfetched} fetched, {nmeas} measured in {time.time()-t0:.0f} s"
        + (f"; {nfail} not fetched" if nfail else ''))
    for host in sorted(dead_hosts):
        log(f"  Warning: {host} kept failing ({last_err.get(host, '?')}), its remaining images were skipped - run again later")
    if time.time() - t0 > CATCH_TIME_BUDGET and len(todo) > nmeas:
        log(f"  time budget used up; run again to measure the remaining {len(todo) - nmeas}")

    # 5. The light curve
    rows = []
    errors = {}
    for i in chosen:
        res = measured.get(mkey(i))
        if res is None: continue
        fam, filt = str(images['family'][i]), str(images['filt'][i])
        if 'error' in res:
            key = f"{fam}: {res['error'].split(': ', 1)[-1]}"
            errors[key] = errors.get(key, 0) + 1
            continue
        rows.append((float(images['mjd'][i]), f'{fam} {filt}', fam, filt, CALIBRATION[(fam, filt)][0],
                     res['mag'], res['magerr'], res['limit'], res['zp_scatter'], res['nref'], res['fwhm'], res['color_term'],
                     str(images['source'][i]), str(images['product_id'][i])))
    if errors:
        log("  not measured:")
        for k in sorted(errors):
            log(f"    {k} - {errors[k]}")
    if not rows:
        log("Warning: no image could be measured")
        return
    tab = Table(rows=rows, names=('mjd', 'band', 'survey', 'filter', 'refband', 'mag', 'magerr', 'limit', 'zp_scatter',
                                  'nref', 'fwhm_arcsec', 'color_term', 'source', 'product_id'))
    tab.sort('mjd')

    log_conversion(log, 'CATCH',
                   'm = m_instr + ZP + C*(colour), per image, onto Gaia DR3 synthetic photometry',
                   {'colour': ('the target\'s own', 'Gaia DR3 synthetic photometry' if it is not None else 'not available, 0 used')},
                   npoints=int(np.isfinite(tab['mag']).sum()),
                   note='unfiltered surveys are put on r; their broad response differs from r for very red or '
                        'emission-line objects')
    g_minus_r, g_minus_r_origin = assumed_color(config, 'g_minus_r')
    tab['mag_g'] = np.where(tab['refband'] == 'gmag', tab['mag'],
                            np.where(tab['refband'] == 'rmag', r_to_g(np.asarray(tab['mag'], float), g_minus_r), np.nan))
    log_conversion(log, 'CATCH', R_TO_G_FORMULA, {'(g - r)': (g_minus_r, g_minus_r_origin)},
                   npoints=int(np.sum(np.isfinite(tab['mag_g']) & (tab['refband'] == 'rmag'))),
                   note='only for the combined light curve; the r-calibrated bands are kept as measured')
    log_bands(log, 'CATCH', [
        {'label': b, 'kind': 'calibrated', 'npoints': int(np.sum((tab['band'] == b) & np.isfinite(tab['mag']))),
         'note': f"{int(np.sum((tab['band'] == b) & ~np.isfinite(tab['mag'])))} upper limits"}
        for b in sorted(set(tab['band']))
    ] + [{'label': 'g (conv.)', 'kind': 'derived', 'npoints': int(np.isfinite(tab['mag_g']).sum()),
          'note': 'g and r bands on the common g scale'}])

    with plots.figure_saver(os.path.join(basepath, 'catch_lc.png'), figsize=(12, 4), show=show) as fig:
        ax = fig.add_subplot(1, 1, 1)
        tt = Time(tab['mjd'], format='mjd').datetime
        for b in sorted(set(tab['band'])):
            k = (tab['band'] == b) & np.isfinite(tab['mag'])
            if k.any():
                plot_with_errors(ax, tt[k], tab['mag'][k], tab['magerr'][k], color=BAND_COLORS.get(b), label=b)
            k = (tab['band'] == b) & ~np.isfinite(tab['mag']) & np.isfinite(tab['limit'])
            if k.any():
                ax.plot(tt[k], tab['limit'][k], 'v', color=BAND_COLORS.get(b), alpha=0.4, ms=4)
        ax.invert_yaxis(); ax.grid(alpha=0.2); ax.legend(fontsize=8, ncol=2)
        ax.set_ylabel('Magnitude'); ax.set_xlabel('Time')
        ax.set_title(f"{config['target_name']} - archival survey images (CATCH)")
    log("CATCH lightcurve plot saved to file:catch_lc.png")

    tab.write(os.path.join(basepath, 'catch.vot'), format='votable', overwrite=True)
    tab.write(os.path.join(basepath, 'catch.txt'), format='ascii.commented_header', overwrite=True)
    log("CATCH data written to file:catch.vot")


def _cutout_url(url):
    """The CATCH cutout URL, asking for at least CUTOUT_ARCMIN (PS1: CUTOUT_ARCMIN_PS1)."""
    if 'ps1images.stsci.edu' in url:                                   # size in 0.25" pixels
        return re.sub(r'([?&]size=)\d+', lambda m: f"{m.group(1)}{int(CUTOUT_ARCMIN_PS1 * 240)}", url)
    if 'skymapper' in url:                                             # SIZE in degrees
        return re.sub(r'([?&]SIZE=)[0-9.]+', lambda m: f"{m.group(1)}{max(float(m.group(0).split('=')[1]), CUTOUT_ARCMIN / 60):.4f}", url)
    def sbn(m):                                                        # size=5.00arcmin or size=0.16deg
        v = float(m.group(2)) * (60 if m.group(3) == 'deg' else 1)
        return f"{m.group(1)}{max(v, CUTOUT_ARCMIN):.2f}arcmin"
    return re.sub(r'([?&]size=)([0-9.]+)(arcmin|deg)', sbn, url)


def disk(r):
    """Circular footprint of radius r pixels."""
    n = int(np.ceil(r)); yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    return xx ** 2 + yy ** 2 <= r ** 2


def _saturation_level(values):
    """Where the image saturates, from its own pixels: the headers' SATURATE is not
    to be trusted (Catalina says 65535 on frames that clip at ~58900; PS1 warps are
    rescaled). Several pixels at the maximum make a plateau, and 90% of it is taken
    as where the response stops being linear; with no plateau nothing is saturated."""
    values = np.asarray(values, float)
    if not len(values):
        return None
    vmax = float(np.max(values))
    if vmax <= 0 or np.sum(values >= vmax - 0.005 * vmax) < 3:
        return None
    return 0.9 * vmax


def _coarse_shift(ox, oy, cx, cy, shape, fwhm):
    """Pixel shift (dx, dy) taking detections onto catalogue stars, or None if no clear peak."""
    ox, oy = np.asarray(ox, float), np.asarray(oy, float)
    inside = (cx > -shape[1] / 3) & (cx < shape[1] * 4 / 3) & (cy > -shape[0] / 3) & (cy < shape[0] * 4 / 3)
    cx, cy = np.asarray(cx, float)[inside], np.asarray(cy, float)[inside]
    if len(ox) < 5 or len(cx) < 5:
        return None
    dx = (cx[None, :] - ox[:, None]).ravel(); dy = (cy[None, :] - oy[:, None]).ravel()
    r = min(shape) / 3; ok = (np.abs(dx) < r) & (np.abs(dy) < r)
    step = max(2 * fwhm, 3.0); edges = np.arange(-r, r + step, step)
    h, _, _ = np.histogram2d(dx[ok], dy[ok], bins=(edges, edges))
    i, j = np.unravel_index(np.argmax(h), h.shape)
    if h[i, j] < max(5, 0.25 * len(ox)) or h[i, j] < 3 * np.mean(h[h > 0]):
        return None
    sel = ok & (np.abs(dx - 0.5 * (edges[i] + edges[i + 1])) < step) & (np.abs(dy - 0.5 * (edges[j] + edges[j + 1])) < step)
    return float(np.median(dx[sel])), float(np.median(dy[sel]))


def _measure_image(fn, cat, ref, col, ra, dec, tcol):
    """Calibrated magnitude (or upper limit) of the target on one cutout."""
    astropy_log.setLevel('ERROR')
    warnings.simplefilter('ignore')
    with fits.open(fn) as hdul:
        hdu = next(h for h in hdul if h.data is not None and np.ndim(h.data) == 2)
        image = hdu.data.astype(float); header = hdu.header.copy()
    # NEAT headers hold a TAN WCS and also PLTSCALE/XPIXELSZ, which astropy takes
    # for a DSS plate solution with no coefficients and fails on
    if 'CTYPE1' in header and 'AMDX1' not in header:
        for k in ('PLTSCALE', 'XPIXELSZ', 'YPIXELSZ', 'PLTRAH', 'PLTRAM', 'PLTRAS', 'PLTDECSN', 'PLTDECD', 'PLTDECM', 'PLTDECS'):
            header.remove(k, ignore_missing=True)
    wcs = WCS(header)
    if not wcs.has_celestial:
        raise ValueError('no WCS')
    mask = ~np.isfinite(image)
    if np.all(mask):
        raise ValueError('empty cutout')
    sat = _saturation_level(image[~mask])
    image[mask] = np.median(image[~mask])
    pixscale = float(np.mean(proj_plane_pixel_scales(wcs.celestial)))      # deg / pixel
    x0, y0 = (float(v) for v in wcs.world_to_pixel(SkyCoord(ra, dec, unit='deg')))
    if not (10 < x0 < image.shape[1] - 10 and 10 < y0 < image.shape[0] - 10):
        raise ValueError('target off the cutout')
    if np.any(mask[max(int(y0) - 3, 0):int(y0) + 4, max(int(x0) - 3, 0):int(x0) + 4]):
        raise ValueError('target on masked pixels')
    obj = photometry.get_objects_sep(image, mask=mask, aper=1.0, bkgann=(2.5, 4.0), fwhm=True,
                                     thresh=3.0, wcs=wcs, edge=10, sn=5, bg_size=32, verbose=False)
    if obj is None or len(obj) < 5:
        raise ValueError('too few stars detected')
    fwhm = float(np.median(obj['fwhm'][obj['flags'] == 0])) if 'fwhm' in obj.colnames and np.any(obj['flags'] == 0) \
        else float(np.median(obj['fwhm']))
    if not np.isfinite(fwhm) or fwhm <= 0:
        raise ValueError('no FWHM')
    if sat is not None:
        # saturated stars (and the target, below) are left out: their flux is underestimated
        satmask = binary_dilation((image >= sat) & ~mask, disk(max(1.5 * fwhm, 2.0)))
        ix = np.clip(np.round(np.asarray(obj['x'])).astype(int), 0, image.shape[1] - 1)
        iy = np.clip(np.round(np.asarray(obj['y'])).astype(int), 0, image.shape[0] - 1)
        obj['flags'] = np.asarray(obj['flags']) | np.where(satmask[iy, ix], 0x004, 0)
        if satmask[int(round(y0)), int(round(x0))]:
            raise ValueError('target saturated')
    cat_ok = cat[np.isfinite(cat[ref]) & np.isfinite(cat[col[0]]) & np.isfinite(cat[col[1]])]
    # Archival astrometry can be off by many arcseconds (LONEOS cutouts by ~15");
    # where the detections do not land on the catalogue, refine the WCS on it
    # judged on the brightest detections only, as many as there are catalogue stars
    # in the field: the catalogue stops at G ~ 17.65, so fainter detections of a
    # deep image have no counterpart and their distance to one means nothing
    ccat = SkyCoord(cat_ok['RAJ2000'], cat_ok['DEJ2000'], unit='deg')
    fx, fy = wcs.world_to_pixel(ccat)
    in_frame = (fx > 0) & (fx < image.shape[1]) & (fy > 0) & (fy < image.shape[0])
    n_in = int(np.sum(in_frame))
    if n_in < 5:
        raise ValueError('too few calibration stars on the cutout')
    bright = np.argsort(-np.asarray(obj['flux'], float))[:max(2 * n_in, 10)]
    oc = SkyCoord(obj['ra'][bright], obj['dec'][bright], unit='deg')
    # from the catalogue side: do the stars in the frame have a detection where expected?
    _, sep2d, _ = ccat[in_frame].match_to_catalog_sky(oc)
    if np.median(sep2d.arcsec) > max(0.5 * fwhm * pixscale * 3600, 1.0):
        # pointing errors beyond the refinement's reach (NEAT: ~1') - first a shift,
        # from the peak of the detection-to-catalogue offsets
        d = _coarse_shift(obj['x'][bright], obj['y'][bright], fx, fy, image.shape, fwhm)
        if d is not None:
            wcs = wcs.deepcopy(); wcs.wcs.crpix = wcs.wcs.crpix - np.asarray(d)
            obj['ra'], obj['dec'] = wcs.all_pix2world(obj['x'], obj['y'], 0)
        if not wcs.wcs.has_cd():
            # the refinement wants a CD matrix; NEAT gives CDELT/CROTA
            cd = wcs.celestial.pixel_scale_matrix
            wcs = wcs.deepcopy(); del wcs.wcs.pc; wcs.wcs.cdelt = [1.0, 1.0]; wcs.wcs.cd = cd; wcs.wcs.set()
        wcs1 = pipeline.refine_astrometry(obj, cat_ok, sr=max(30 / 3600, 5 * fwhm * pixscale), wcs=wcs,
                                          order=1, cat_col_mag=ref, verbose=False)
        if wcs1 is None:
            raise ValueError('astrometry could not be refined')
        wcs = wcs1
        obj['ra'], obj['dec'] = wcs.all_pix2world(obj['x'], obj['y'], 0)
        x0, y0 = (float(v) for v in wcs.world_to_pixel(SkyCoord(ra, dec, unit='deg')))
        if not (10 < x0 < image.shape[1] - 10 and 10 < y0 < image.shape[0] - 10):
            raise ValueError('target off the cutout')
    m = pipeline.calibrate_photometry(obj, cat_ok, sr=max(0.5 * fwhm * pixscale, 1.0 / 3600),
                                      cat_col_mag=ref, cat_col_mag1=col[0], cat_col_mag2=col[1],
                                      order=0, robust=True, verbose=False)
    if not m or len(m['zero']) < 5:
        raise ValueError('photometric calibration failed')
    tgt = Table({'ra': [ra], 'dec': [dec], 'x': [x0], 'y': [y0], 'flux': [0.0], 'fluxerr': [0.0],
                 'mag': [0.0], 'magerr': [0.0], 'flags': [0]})
    tgt = photometry.measure_objects(tgt, image, aper=1.0, bkgann=(2.5, 4.0), fwhm=fwhm, mask=mask, bg_size=32, verbose=False)
    flux, ferr = float(tgt['flux'][0]), float(tgt['fluxerr'][0])
    ct = m.get('color_term'); ct = float(np.atleast_1d(ct)[0]) if ct is not None else 0.0
    resid = np.asarray(m['zero'], float) - np.asarray(m['zero_model'], float)
    resid = resid[np.isfinite(resid)]
    zp_scatter = float(1.4826 * np.median(np.abs(resid))) if len(resid) else np.nan
    if not zp_scatter <= CATCH_MAX_ZP_SCATTER:
        raise ValueError('calibration scatter too large')
    def calib(minstr):
        return float(minstr + m['zero_fn'](np.array([x0]), np.array([y0]), np.array([minstr]))[0] + ct * tcol)
    def calib_err(minstr):
        e = m['zero_fn'](np.array([x0]), np.array([y0]), np.array([minstr]), get_err=True)
        return float(np.atleast_1d(e)[0])
    lim = calib(-2.5 * np.log10(CATCH_MIN_SNR * ferr)) if ferr > 0 else np.nan
    if ferr > 0 and flux > CATCH_MIN_SNR * ferr:
        mi = -2.5 * np.log10(flux)
        zerr = calib_err(mi)
        mag, magerr = calib(mi), float(np.hypot(1.0857 * ferr / flux, zerr if np.isfinite(zerr) else 0.0))
    else:
        mag, magerr = np.nan, np.nan
    return {'mag': mag, 'magerr': magerr, 'limit': lim, 'zp_scatter': zp_scatter, 'nref': int(np.sum(np.isfinite(m['zero']))),
            'fwhm': fwhm * pixscale * 3600, 'color_term': ct}
