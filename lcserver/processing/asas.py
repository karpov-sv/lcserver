"""ASAS-SN lightcurve acquisition module.

Acquires ASAS-SN (All-Sky Automated Survey for Supernovae) lightcurves from
Sky Patrol V3, which replaced V2 and its client on 1 December 2026.
"""

import os
import numpy as np
import requests

from astropy.table import Table
from astropy.time import Time

# STDPipe
from stdpipe import plots

from .. import surveys
from ..surveys import survey_source, get_output_files
from .utils import (SourceError, cleanup_paths, cached_votable_query,
                    quality_field, quality_level, log_bands, log_conversion,
                    plot_with_errors,
                    assumed_color, v_to_g, V_TO_G_FORMULA,
                    QUALITY_STANDARD, QUALITY_RELAXED, QUALITY_PUBLISHED)


# Sky Patrol V3: a plain HTTP API with no client to install. A cone search
# over its catalogue finds the star, and the star's light curve is asked for
# by its id - in ECSV, which keeps the column types and units, and with the
# full set of columns, the seeing among them.
ASAS_V3_URL = 'https://asassn-v3.ifa.hawaii.edu/v3'
ASAS_V3_TIMEOUT = (10, 180)

# The quality bits the survey's own website hides by default - a bad pixel in
# the aperture, an image not marked good, an over-subtracted pixel, and the
# worst tenth of the astrometric and zero-point fits - less the saturated
# pixel. That one is set on nearly every point of a star brighter than about
# 9.5 mag, the good ones with the bad: CX Dra, 5 Per and HR Car are measured
# well in V3 and would lose their whole light curve to it.
ASAS_V3_BAD = 0x615
ASAS_V3_SATURATED = 0x2

# How much fainter than the V3 catalogue puts a saturated star a camera's
# median may come out before the camera is taken to have failed on it. The
# failure is several magnitudes, not a fraction of one: PU Gem, at 5.7, reads
# 11.2 to 11.6 on four of its g cameras and 6.2 on the fifth at the same
# epochs, and HD 7252, at 7.0, reads 10.7 to 11.7 on all of them.
ASAS_CAMERA_MARGIN = 1.5

# A non-detection is reported as a magnitude equal to the image's limit, with
# this error - and V2 labelled most of them good all the same. V3 says which
# rows are detections, and this is kept as a second check: reading the columns
# for what they say is not a judgement, so this much is done at every level of
# filtering.
ASAS_NODATA_ERR = 99.0

# How much shallower than usual an image may be before what it says about the
# star is not worth having. Cloud and haze cost depth, and a star measured
# through them comes out too faint - the two correlate at -0.6 in the g band.
# Half a magnitude is the knee: a quarter gains two hundredths of scatter and
# costs another few per cent of the points.
ASAS_DEPTH_MARGIN = 0.5

# How much worse than usual the seeing may be before a saturated star's
# photometry is not to be trusted, in the pixels the survey quotes it in. Only
# applied where the star is saturated: elsewhere it costs a quarter of the
# points and buys almost nothing.
ASAS_SEEING_MARGIN = 0.35

# How much larger than usual a point's error may be. Judged against the
# star's own errors in the band rather than a fixed number: V3 quotes errors
# four times V2's, close to the real scatter, and the 0.05 mag this source
# cut V2 at would keep a few per cent of a 16th magnitude star.
ASAS_ERR_MARGIN = 3.0

# Where the survey's own catalogue papers put saturation. V3 flags a saturated
# pixel in the aperture, but a star near the limit loses flux to the wings of
# a clipped profile before any pixel is flagged, and the quoted errors say
# nothing about it - photon noise on a clipped profile - so a word in the log
# is all that can be offered.
ASAS_SATURATION = 11.5


def _v3_get(path, **params):
    """A Sky Patrol V3 reply, raising SourceError with the reason it gives.

    The service answers its errors in JSON with a message of its own - a
    storage outage, a rate limit with the seconds to wait - which says more
    than the status code does.
    """
    res = requests.get(f"{ASAS_V3_URL}/{path}", params=params,
                       timeout=ASAS_V3_TIMEOUT)

    if not res.ok:
        try:
            reason = res.json().get('message') or res.json().get('error')
        except ValueError:
            reason = res.text[:200]
        raise SourceError(f"Sky Patrol V3 answered {res.status_code} - {reason}")

    return res


@survey_source(
    name='ASAS-SN',
    short_name='ASAS-SN',
    state_acquiring='acquiring ASAS-SN lightcurve',
    state_acquired='ASAS-SN lightcurve acquired',
    log_file='asas.log',
    output_files=['asas.log', 'asas_lc.png', 'asas.vot', 'asas.txt'],
    button_text='Get ASAS-SN lightcurve',
    form_fields={
        'asas_quality': quality_field({
            QUALITY_STANDARD: 'Drop what was measured through cloud as well',
            QUALITY_RELAXED: 'Drop what the survey calls bad',
            QUALITY_PUBLISHED: 'None - every detection as published',
        }),
    },
    help_text='All-Sky Automated Survey for Supernovae',
    order=20,
    about=(
        "ASAS-SN, the All-Sky Automated Survey for Supernovae - twenty "
        "small telescopes covering the whole visible sky nightly in V and g "
        "since 2012, and the best-sampled modern record for anything "
        "brighter than about 17th magnitude."),
    about_links=[
        ('ASAS-SN', 'https://asas-sn.osu.edu/'),
        ('ASAS-SN variable stars', 'https://asas-sn.osu.edu/variables'),
        ('Sky Patrol V3', 'https://asassn-v3.ifa.hawaii.edu/'),
    ],
    acknowledgement=(
        "When using ASAS-SN Sky Patrol V3 data in publications, cite the V3 "
        "paper (Shappee et al., in prep.), Kochanek et al. (2017) and Shappee "
        "et al. (2014), and give the release id of the data used - it is in "
        "the log of the step."),
    # Lightcurve metadata
    votable_file='asas.vot',
    lc_bands=[
        surveys.band('V', 'mag_V', 'mag_err', surveys.BAND_NATIVE,
                     filter_column='phot_filter', filter_value='V',
                     color='#1f77b4', note='as reported by ASAS-SN'),
        surveys.band('g', 'mag_g_nat', 'mag_err', surveys.BAND_NATIVE,
                     filter_column='phot_filter', filter_value='g',
                     color='#17becf', note='as reported by ASAS-SN'),
        surveys.band('g (conv.)', 'mag_g', 'mag_err', surveys.BAND_DERIVED,
                     color='#9edae5',
                     note='V and g put on a common g scale using an assumed g - r',
                     combined=True),
    ],
    # The combined light curve wants everything on one scale
    lc_mag_column='mag_g',
    lc_err_column='mag_err',
    lc_filter_column='phot_filter',
    lc_color='#1f77b4',
    lc_mode='magnitude',
    lc_short=True,
    # Template metadata
    template_layout='with_cutout',
)
def target_asas(config, basepath=None, verbose=True, show=False):
    """
    Get ASAS-SN lightcurve.

    Parameters
    ----------
    config : dict
        Configuration dictionary with target coordinates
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
    cleanup_paths(get_output_files('asas'), basepath=basepath)

    if 'target_ra' not in config or 'target_dec' not in config:
        raise RuntimeError("Cannot operate without target coordinates")

    # Cache raw query results before color conversion
    ra = config.get('target_ra')
    dec = config.get('target_dec')
    asas_sr = config.get('asas_sr', 10.0)
    # Named apart from what V2 left in the cache, whose columns are not these
    cache_name = f"asas_v3_{ra:.4f}_{dec:.4f}_{asas_sr:.1f}.vot"

    with cached_votable_query(cache_name, basepath, log, 'ASAS-SN', refresh=refresh_cache) as cache:
        if not cache.hit:
            # Query ASAS-SN - only if not cached
            log(f"Requesting ASAS-SN lightcurve for {config['target_name']} within {asas_sr:.1f} arcsec")

            try:
                rows = _v3_get('stars/cone', ra=ra, dec=dec, r=asas_sr).json()['rows']

                if rows:
                    star = min(rows, key=lambda _: _['sep_arcsec'])
                    log(f"Sky Patrol V3 star {star['star_id']} ({star['name']}) "
                        f"at {star['sep_arcsec']:.1f} arcsec, g = {star['mag']:.2f}")

                    res = _v3_get(f"stars/{star['star_id']}/lc",
                                  format='ecsv', cols='full')
                    asas_raw = Table.read(res.text, format='ascii.ecsv')
            except SourceError as e:
                raise SourceError(f"could not query ASAS-SN - {e}")
            except Exception as e:
                # Raised rather than passed over: what followed was a report of
                # no data, which is what an archive that is down looks like
                # from the outside
                raise SourceError("could not query ASAS-SN - "
                                  f"{type(e).__name__}: {e}")

            if not rows or not len(asas_raw):
                cache.save_empty()
                # Not every star V2 had: V3 is a catalogue of what Gaia puts
                # brighter than g = 18, so a variable Gaia caught faint is not
                # in it, however bright it gets
                log(f"Warning: No ASAS-SN data found - no Sky Patrol V3 star "
                    f"within {asas_sr:.1f} arcsec, and V3 holds only the stars "
                    f"Gaia puts brighter than g = 18"
                    if not rows else "Warning: No ASAS-SN data found")
                return

            # What V2 called it, which everything below and the light curve
            # viewer read it by
            asas_raw.rename_column('band', 'phot_filter')

            # Where the V3 catalogue puts the star, for judging below whether
            # a camera has measured it at all. A column rather than metadata,
            # which a VOTable does not bring back.
            asas_raw['catalog_mag'] = float(star['mag'])

            # Unsigned, as V3 stores them - quality, detected, the image number
            # - which a VOTable has no type for
            for name in asas_raw.colnames:
                if asas_raw[name].dtype.kind == 'u':
                    asas_raw[name] = asas_raw[name].astype(np.int64)

            # The header holds the citation, the BibTeX and the curves in
            # nested lists, none of which a VOTable can keep; the release is
            # what is to be cited, and the star what it was asked for by
            meta = asas_raw.meta
            asas_raw.meta = {
                'v3_star_id': star['star_id'], 'v3_name': star['name'],
                'release_id': str(meta.get('release_id', '')),
                'serve_id': str(meta.get('serve_id', '')),
            }

            log(f"Sky Patrol V3 release {asas_raw.meta['release_id']}")

            # Cache raw query results
            cache.save(asas_raw)

        # Use cached or freshly queried raw data
        asas = cache.data

    # Nothing here, and cached as nothing - the helper has said so already
    if asas is None:
        return

    log(f"{len(asas)} ASAS-SN data points found")

    quality = quality_level(config, 'asas')

    # What the survey did not measure at all. A non-detection carries the
    # image's limiting magnitude in the magnitude column, so left in it reads
    # as the star having faded by several magnitudes.
    good = ((asas['detected'] == 1) & np.isfinite(asas['mag'])
            & (asas['mag_err'] < ASAS_NODATA_ERR))

    if not np.all(good):
        log(f"  {int(np.sum(~good))} of them are not detections but upper limits")

    flags = np.asarray(asas['quality'], dtype=int)

    if quality != QUALITY_PUBLISHED:
        # The quality bits the survey's own website hides
        flagged = good & ((flags & ASAS_V3_BAD) != 0)

        if np.any(flagged):
            log(f"  {int(np.sum(flagged))} detections carry a quality flag the "
                f"survey hides by default")

        saturated = good & ((flags & ASAS_V3_SATURATED) != 0)

        if np.any(saturated):
            log(f"  {int(np.sum(saturated))} detections have a saturated pixel "
                f"in the aperture - kept, as the flag does not tell a good "
                f"measurement of a bright star from a bad one")

        good &= (flags & ASAS_V3_BAD) == 0

        # What does: a saturated star can fail on a whole camera at once, which
        # then reads it four or five magnitudes too faint at every epoch while
        # another camera reads it right. Judged by the camera's median against
        # the catalogue, so that an eclipse or a fade survives, and only for a
        # star bright enough to saturate - a faint variable is never touched.
        catalog = (float(asas['catalog_mag'][0])
                   if 'catalog_mag' in asas.colnames else None)

        if catalog is not None and np.isfinite(catalog) and catalog < ASAS_SATURATION:
            for fn in ['g', 'V']:
                band = good & (asas['phot_filter'] == fn)

                for camera in np.unique(np.asarray(asas['camera'])[band]):
                    here = band & (asas['camera'] == camera)
                    median = np.median(np.asarray(asas['mag'])[here])

                    if median > catalog + ASAS_CAMERA_MARGIN:
                        log(f"Warning: dropping the {int(np.sum(here))} {fn} "
                            f"points of camera {camera} - its median {median:.1f} "
                            f"is {median - catalog:.1f} mag fainter than the "
                            f"{catalog:.1f} the V3 catalogue gives, a saturated "
                            f"star measured wrong rather than the star")
                        good &= ~here

    # Band by band, since the two cameras differ in what they reach and in what
    # they saturate at, and since the star has a different brightness in each
    for fn in ['g', 'V']:
        here = good & (asas['phot_filter'] == fn)

        if np.sum(here) < 10:
            continue

        # Errors far beyond what this star usually has in this band - which
        # says little about a saturated star, whose errors are photon noise on
        # a profile that lost its peak
        if quality != QUALITY_PUBLISHED:
            usual = np.median(np.asarray(asas['mag_err'])[here])
            noisy = here & (asas['mag_err'] > ASAS_ERR_MARGIN * usual)

            if np.any(noisy):
                log(f"Warning: dropping {int(np.sum(noisy))} {fn} points with "
                    f"errors over {ASAS_ERR_MARGIN:.0f} times the usual "
                    f"{usual:.3f} mag")
                good &= ~noisy
                here &= ~noisy

        # An image taken through cloud reaches shallower and measures the star
        # too faint. Judged against the depth this band usually reaches on this
        # star rather than against a fixed number.
        if quality == QUALITY_STANDARD and 'limit' in asas.colnames:
            usual = np.median(asas['limit'][here])
            shallow = here & (asas['limit'] < usual - ASAS_DEPTH_MARGIN)

            if np.any(shallow):
                log(f"Warning: dropping {int(np.sum(shallow))} {fn} points from "
                    f"images over {ASAS_DEPTH_MARGIN:.1f} mag shallower than "
                    f"the usual {usual:.1f}")
                good &= ~shallow
                here &= ~shallow

        # Not every saturated point is flagged, and nothing can undo it: the star has lost
        # flux to a clipped profile, so what is left scatters to the faint side
        # only. Said plainly, as the light curve looks like variability.
        median = np.median(np.asarray(asas['mag'])[here])

        if median >= ASAS_SATURATION:
            continue

        log(f"Warning: {fn} = {median:.1f} is past the {ASAS_SATURATION:.1f} "
            f"ASAS-SN saturates at - this scatter is the survey, not the star")

        # Where the survey corrects a saturated star it corrects a bleed trail,
        # and in poor seeing that correction is the likeliest to fail: on the
        # star this was found on, the points a magnitude and more below the
        # rest were taken in the worst seeing of the run and carry a tenth of
        # its flux. Only for a saturated star, and only at this level: seeing
        # costs an ordinary star nothing, and a third of the points is too much
        # to pay for nothing.
        if quality == QUALITY_STANDARD and 'fwhm' in asas.colnames:
            fwhm = np.asarray(asas['fwhm'], dtype=float)

            usual = np.median(fwhm[here])
            blurred = here & (fwhm > usual + ASAS_SEEING_MARGIN)

            if np.any(blurred):
                log(f"Warning: dropping {int(np.sum(blurred))} of those {fn} "
                    f"points taken in seeing worse than "
                    f"{usual + ASAS_SEEING_MARGIN:.2f} px, where that "
                    f"correction fails")
                good &= ~blurred

    for fn in ['g', 'V']:
        idx = asas['phot_filter'] == fn
        log(f"  {fn}: {np.sum(idx)} total, {np.sum(idx & good)} kept")

    # Barycentric, in TDB, where V2 gave heliocentric JD
    asas['time'] = Time(asas['bjd'], format='jd', scale='tdb')

    log("Earliest: ", asas['time'].min().datetime.strftime('%Y-%m-%d %H:%M:%S'))
    log("  Latest: ", asas['time'].max().datetime.strftime('%Y-%m-%d %H:%M:%S'))

    asas['mjd'] = asas['time'].mjd

    # Native measurements, kept per band, and the common g scale built from them
    asas['mag_V'] = np.nan
    asas['mag_g_nat'] = np.nan
    asas['mag_g'] = np.nan

    g_minus_r, g_minus_r_origin = assumed_color(config, 'g_minus_r')

    # Plot lightcurve
    with plots.figure_saver(os.path.join(basepath, 'asas_lc.png'), figsize=(12, 4), show=show) as fig:
        ax = fig.add_subplot(1, 1, 1)

        idx = good

        idx_V = idx & (asas['phot_filter'] == 'V')
        idx_g = idx & (asas['phot_filter'] == 'g')

        # Native magnitudes, exactly as ASAS-SN reports them
        asas['mag_V'][idx_V] = asas['mag'][idx_V]
        asas['mag_g_nat'][idx_g] = asas['mag'][idx_g]

        # ... and the same points carried onto a common g scale
        asas['mag_g'][idx_V] = v_to_g(asas['mag'][idx_V], g_minus_r)
        asas['mag_g'][idx_g] = asas['mag'][idx_g] - 0.013 - 0.145*g_minus_r - 0.019*g_minus_r**2

        log_conversion(
            log, 'ASAS-SN',
            V_TO_G_FORMULA,
            {'(g - r)': (g_minus_r, g_minus_r_origin)},
            npoints=int(np.sum(idx_V)),
            note='the colour is assumed constant over the whole light curve',
        )
        log_conversion(
            log, 'ASAS-SN',
            'g = g_ASAS - 0.013 - 0.145*(g-r) - 0.019*(g-r)^2',
            {'(g - r)': (g_minus_r, g_minus_r_origin)},
            npoints=int(np.sum(idx_g)),
        )

        plot_with_errors(ax, asas[idx_V]['time'].datetime, asas[idx_V]['mag_g'],
                         asas[idx_V]['mag_err'], label='V conv. to g')
        plot_with_errors(ax, asas[idx_g]['time'].datetime, asas[idx_g]['mag_g'],
                         asas[idx_g]['mag_err'], label='g')

        log_bands(log, 'ASAS-SN', [
            {'label': 'V', 'kind': 'native', 'npoints': int(np.sum(idx_V)),
             'note': 'as reported by ASAS-SN'},
            {'label': 'g', 'kind': 'native', 'npoints': int(np.sum(idx_g)),
             'note': 'as reported by ASAS-SN'},
            {'label': 'g (conv.)', 'kind': 'derived', 'npoints': int(np.sum(idx_V | idx_g)),
             'note': 'both bands on the common g scale'},
        ])

        ax.invert_yaxis()
        ax.grid(alpha=0.2)

        ax.legend()
        ax.set_ylabel('g')
        ax.set_xlabel('Time')
        ax.set_title(f"{config['target_name']} - ASAS-SN")

    # Time cannot be serialized to VOTable
    asas[[_ for _ in asas.columns if _ != 'time']].write(os.path.join(basepath, 'asas.vot'),
                                                         format='votable', overwrite=True)
    asas[[_ for _ in asas.columns if _ != 'time']].write(os.path.join(basepath, 'asas.txt'),
                                                         format='ascii.commented_header', overwrite=True)
    log("ASAS-SN data written to file:asas.vot")
    log("ASAS-SN data written to file:asas.txt")
