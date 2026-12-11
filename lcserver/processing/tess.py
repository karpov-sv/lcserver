"""TESS lightcurve acquisition module.

Acquires TESS (Transiting Exoplanet Survey Satellite) lightcurves.
"""

import os
import shutil
import numpy as np

from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.time import Time

# STDPipe
from stdpipe import plots

from ..surveys import survey_source, get_output_files
from .utils import (break_at_gaps, cleanup_paths, cached_lightkurve_search,
                    download_tars_lightcurve, download_tequila_lightcurve,
                    drop_mast_downloads, mast_download_dir,
                    mission_quality_mask, log_quality, quality_field,
                    quality_level, BINNING_CHOICES, bin_width, bin_sector,
                    unmask, select_raw_flux, check_detrending,
                    QUALITY_STANDARD, QUALITY_RELAXED, QUALITY_PUBLISHED)
from .tess_pixel import target_tess_pixel


# The reductions TESS light curves come from, in the order they are preferred
# when the choice is left open. Two more can be asked for by name but are not
# among them, as each answers a narrower question than "the light curve of
# this star". TEQUILA covers only the prime mission at half-hour cadence, its
# timestamps sit a quarter of an hour from everyone else's, and where it
# overlaps QLP it measures the same thing slightly less precisely; what it has
# that they do not is the faint end, as it looks for what varies in the
# difference images rather than at what the TIC lists, and so reaches the
# variables and the transients the others had no target for. TARS detrends
# against the other pixels of its own camera rather than fitting the star's
# own trend away, which is what keeps a rotation signal that spans days
# intact where the others flatten it - at the price of a bare light curve,
# with no uncertainties and no flags.
#
# Three more come after them, for the sectors none of those has: TGLC and
# GSFC-ELEANOR-LITE, which measured every star down to G or T = 16 in the
# full-frame images, TGLC fitting the PSF of the neighbours out of it, and
# PATHOS, which did the same for the stars of open clusters. All three cover
# the first years of the mission only, where QLP and TESS-SPOC have the
# brighter stars already - what they add is the fainter and the blended ones.
TESS_AUTHORS = ['TESS-SPOC', 'QLP', 'SPOC', 'TGLC', 'GSFC-ELEANOR-LITE', 'PATHOS']

# The other pipelines lightkurve reads, and which of their columns is the
# corrected flux and which the raw one. Two of them are asked for by name only.
# TASOC's are for the bright stars, which SPOC has as well, and are corrected
# for asteroseismology - the slow variability removed as the systematics are.
# CDIPS measured the stars of clusters and young associations, as magnitudes,
# and its corrected ones are TFA-detrended against the stars around them,
# which takes the star's own slow variability too.
TESS_HLSP_FLUX = {
    'TGLC': ('cal_psf_flux', 'psf_flux'),
    'GSFC-ELEANOR-LITE': ('corr_flux', 'raw_flux'),
    'PATHOS': ('psf_flux_cor', 'psf_flux_raw'),
    'TASOC': ('flux_corr', 'flux_raw'),
    'CDIPS': ('tfa1', 'irm1'),
}

# How far from the target a TIC entry may be and still be taken as it. A TESS
# pixel is 21 arcsec, so a wider radius is how to reach the light curve of a
# neighbour whose aperture the target falls into when it has none of its own
TESS_SR = 10.0

# The pipelines read here rather than by lightkurve, which cannot open either
TESS_OWN_READERS = {'TEQUILA': download_tequila_lightcurve,
                    'TARS': download_tars_lightcurve}

# What QLP calls its detrended flux, newest name first - the column is
# det_flux from sector 56 on and kspsap_flux before it
QLP_DETRENDED_COLUMNS = ['det_flux', 'kspsap_flux']


def select_hlsp_flux(lc, log, raw=False):
    """The corrected or the raw flux of a pipeline in TESS_HLSP_FLUX, as a flux.

    Each says it its own way, and is put in the one the rest of this module
    reads: a ``flux`` and ``flux_err`` to be normalized by their median, and a
    ``quality`` in the mission's bits where the pipeline keeps them.

    - TASOC's corrected flux is in ppm about zero, which no median normalizes,
      so it is put back about one; its own quality flag marks only the cadences
      with no flux, and its pixel_quality holds the mission's bits.
    - PATHOS keeps the mission's bits as dquality.
    - CDIPS publishes magnitudes, turned into a flux relative to their median,
      and a quality of 'G' for a good point, the rest of them being dropped.
    - A raw column with no error of its own takes the corrected one's, scaled
      to it - TGLC publishes the error of its normalized flux only.
    """
    author = lc.meta.get('AUTHOR')
    corrected, rawcol = TESS_HLSP_FLUX[author]
    column = rawcol if raw else corrected

    if column not in lc.colnames:
        log(f"    Warning: {author} light curve has no {column} column - "
            f"keeping its {lc.meta.get('FLUX_ORIGIN')}")
        return lc

    def values(name):
        return np.ma.filled(np.ma.asarray(getattr(lc[name], 'value', lc[name]),
                                          dtype=float), np.nan)

    if author == 'CDIPS':
        mag = values(column)
        err = values(column.replace('tfa', 'ire').replace('irm', 'ire'))
        good = np.char.strip(np.asarray(lc['irq1']).astype(str)) == 'G'
        mag[~good] = np.nan

        flux = 10**(-0.4*(mag - np.nanmedian(mag)))
        lc[column + '_flux'] = flux
        lc[column + '_flux_err'] = 0.4*np.log(10) * flux * err
        lc = unmask(lc.select_flux(column + '_flux'))
        lc['quality'] = np.zeros(len(lc), dtype=int)

        log(f"    Reading CDIPS {column}, turned from magnitudes into a relative "
            f"flux, {int(np.sum(~good))} points not marked good dropped")
        return lc

    if author == 'TASOC' and column == 'flux_corr':
        lc['flux_corr_rel'] = 1 + values('flux_corr')*1e-6
        lc['flux_corr_rel_err'] = values('flux_corr_err')*1e-6
        column = 'flux_corr_rel'

    scale = None
    if column + '_err' not in lc.colnames:
        # The error the reader put beside the default column, on this one's scale
        default = values(corrected)
        scale = np.nanmedian(values(column)) / np.nanmedian(default)

    err = values('flux_err')
    lc = unmask(lc.select_flux(column))
    if scale is not None:
        lc['flux_err'] = u.Quantity(err * scale, lc['flux'].unit)

    if author == 'TASOC' and 'pixel_quality' in lc.colnames:
        lc['quality'] = np.asarray(lc['pixel_quality'], dtype=int)
    elif author == 'PATHOS' and 'dquality' in lc.colnames:
        lc['quality'] = np.asarray(lc['dquality'], dtype=int)

    log(f"    Reading {author} {column}" + (", as asked" if raw else ""))
    return lc


def select_detrended_flux(lc, log, raw=False):
    """Put the pipeline's corrected flux in the ``flux`` column, or its raw one.

    lightkurve reads pdcsap_flux for the SPOC pipelines, which is the
    corrected one, but sap_flux for QLP, which is not - a QLP light curve so
    read is the raw aperture photometry, with the scattered light ramps still
    in it, and carries the detrended column's uncertainties beside it. Move it
    onto what QLP detrended. Every original column stays in the table.

    The corrections are made for transits, and take away what varies over a
    day or more along with the scattered light - QLP's spline nearly all of
    it, flattening the amplitude and the shape of a variable of such periods.
    With ``raw`` the aperture photometry is kept instead, for
    stars bright enough and varying enough for the ramps not to matter. QLP's
    is already in place, and its detrended uncertainties are on the same
    normalized scale; SPOC's comes with its own.
    """
    origin = lc.meta.get('FLUX_ORIGIN')

    if lc.meta.get('AUTHOR') in TESS_HLSP_FLUX:
        return select_hlsp_flux(lc, log, raw=raw)

    if raw:
        if lc.meta.get('AUTHOR') == 'QLP':
            log(f"    Reading the raw {origin}, as asked")
            return lc
        return select_raw_flux(lc, log)

    if lc.meta.get('AUTHOR') != 'QLP':
        return lc

    for column in QLP_DETRENDED_COLUMNS:
        if column in lc.colnames:
            log(f"    Reading QLP {column}, not the raw {origin}")
            return unmask(lc.select_flux(column))

    log("    Warning: QLP lightcurve has no detrended flux column")

    return lc


@survey_source(
    name='TESS',
    short_name='TESS',
    state_acquiring='acquiring TESS lightcurves',
    state_acquired='TESS lightcurves acquired',
    log_file='tess.log',
    output_files=['tess.log', 'tess_lc_*.vot', 'tess_lc_*.txt', 'tess_lc_*.png'],
    button_text='Get TESS lightcurves',
    form_fields={
        'tess_sr': {
            'type': 'float',
            'label': 'Search radius, arcsec',
            'initial': TESS_SR,
            'required': False,
        },
        'tess_author': {
            'type': 'choice',
            'label': 'Pipeline',
            'choices': [('auto', 'Best available'),
                        ('TESS-SPOC', 'TESS-SPOC'),
                        ('QLP', 'QLP'),
                        ('SPOC', 'SPOC'),
                        ('TGLC', 'TGLC (PSF, to G = 16, early sectors)'),
                        ('GSFC-ELEANOR-LITE', 'GSFC-ELEANOR-LITE (to T = 16, early sectors)'),
                        ('PATHOS', 'PATHOS (PSF, open clusters, sectors 1-26)'),
                        ('TASOC', 'TASOC (bright stars, asteroseismology)'),
                        ('CDIPS', 'CDIPS (clusters and young stars)'),
                        ('TEQUILA', 'TEQUILA (faint variables, sectors 1-26)'),
                        ('TARS', 'TARS (rotation, flux only)'),
                        ('PIXEL', 'Pixel-level (faint or blended stars)')],
            'initial': 'auto',
            'required': False,
        },
        'tess_flux': {
            'type': 'choice',
            'label': 'Flux',
            'choices': [('corrected', 'Corrected by the pipeline (PDCSAP, QLP detrended, ...)'),
                        ('raw', 'Raw photometry (SAP, or the pipeline\'s own)')],
            'initial': 'corrected',
            'required': False,
        },
        'tess_quality': quality_field({
            QUALITY_STANDARD: 'Drop every cadence the mission flagged',
            QUALITY_RELAXED: 'Drop only what the mission calls unusable',
            QUALITY_PUBLISHED: 'None - every cadence as published',
        }),
        'tess_bin': {
            'type': 'choice',
            'label': 'Time resolution',
            'choices': BINNING_CHOICES,
            'initial': 'none',
            'required': False,
        },
    },
    help_text='NASA TESS space telescope',
    order=30,
    about=(
        "TESS, surveying almost the whole sky in sectors of 27 days since "
        "2018 at two minute to half hour cadence. The mission's own light "
        "curves and those of the community pipelines - QLP, TGLC, "
        "GSFC-ELEANOR-LITE, PATHOS, TASOC, CDIPS, TEQUILA and TARS - taken "
        "from MAST."),
    about_links=[
        ('TESS at MAST', 'https://archive.stsci.edu/missions-and-data/tess'),
        ('TESS mission', 'https://tess.mit.edu/'),
        ('TGLC', 'https://archive.stsci.edu/hlsp/tglc'),
        ('GSFC-ELEANOR-LITE', 'https://archive.stsci.edu/hlsp/gsfc-eleanor-lite'),
        ('PATHOS', 'https://archive.stsci.edu/hlsp/pathos'),
        ('TASOC', 'https://archive.stsci.edu/hlsp/tasoc'),
        ('CDIPS', 'https://archive.stsci.edu/hlsp/cdips'),
    ],
    acknowledgement=(
        "This paper includes data collected with the TESS mission, obtained "
        "from the MAST data archive at the Space Telescope Science "
        "Institute (STScI). Funding for US Institutions for the TESS "
        "mission is provided by the NASA Explorer Program. STScI is "
        "operated by the Association of Universities for Research in "
        "Astronomy, Inc., under NASA contract NAS5-26555."),
    # Lightcurve metadata
    votable_file='tess_lc_*.vot',
    lc_flux_column='flux',
    lc_err_column='flux_err',
    lc_quality_column='quality',
    lc_color='#e74c3c',
    lc_mode='flux',
    lc_short=False,
    lc_segment_name='Sector',
    # Template metadata
    template_layout='complex',
    show_cutout=True,
    cutout_skyview='TESS',
    cutout_hips='DSS2/color',
    cutout_fov=0.06,
    additional_plots=['tess_lc_*.png'],
)
def target_tess(config, basepath=None, verbose=True, show=False):
    """
    Get TESS lightcurves.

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

    # Two caches here: the search below, kept as a VOTable like every other
    # source's query, and the files themselves, which lightkurve skips if it
    # has them already. The flag is read rather than consumed - see the other
    # sources - and drops both.
    refresh_cache = bool(config.get('refresh_cache', False))
    if refresh_cache:
        drop_mast_downloads(basepath, 'tess', log)

    # Cleanup stale plots
    cleanup_paths(get_output_files('tess'), basepath=basepath)

    if 'target_ra' not in config or 'target_dec' not in config:
        raise RuntimeError("Cannot operate without target coordinates")

    tess_sr = float(config.get('tess_sr') or TESS_SR)

    # Which reduction to take, in order of preference. Asking for one by name
    # keeps the others out, so that a sector is either that pipeline's or absent
    # rather than quietly falling back to another.
    author = str(config.get('tess_author', 'auto'))
    authors = TESS_AUTHORS if author == 'auto' else [author]
    raw_flux = config.get('tess_flux') == 'raw'

    ra, dec = config.get('target_ra'), config.get('target_dec')

    # Measured here in the full-frame images rather than taken from a
    # pipeline - for stars no pipeline gives a light curve of their own
    if author == 'PIXEL':
        target_tess_pixel(config, basepath, log, show=show, refresh=refresh_cache)
        return

    log(f"Requesting TESS data for {config['target_name']} within {tess_sr:.1f} arcsec"
        + ("" if author == 'auto' else f", from {author} only"))

    # The pipeline is chosen below, among what was found, so it is no part of
    # the search and every choice of it shares the one cache
    cache_name = f"tess_search_{ra:.4f}_{dec:.4f}_{tess_sr}.vot"
    res = cached_lightkurve_search(cache_name, basepath, log, 'TESS',
                                   refresh=refresh_cache,
                                   target=SkyCoord(ra, dec, unit='deg'),
                                   radius=tess_sr*u.arcsec, mission='TESS')

    if not len(res):
        log("Warning: No TESS data found")
        return
    else:
        log(f"{len(res)} data products found")

    # What counts as one target among the products found. Most pipelines name
    # the star and keep that name across its sectors, so its sectors gather
    # under it. TEQUILA names the position on the CCD it measured instead -
    # s0014-cam3-ccd2-x0284-y1546, a different name in every sector - so
    # grouping on what it publishes would make each sector a target of its own.
    tnames = np.array(res.target_name, dtype=object)
    tnames[np.asarray(res.author) == 'TEQUILA'] = 'TEQUILA source'

    # How far each group is, as the nearest of its matches - a group holds one
    # match per sector rather than one match
    tdists = {tname: np.min(res[tnames == tname].distance.value)
              for tname in np.unique(tnames)}

    # Which group each sector was taken from, so that a further one does not
    # repeat it. A TESS pixel is 21 arcsec, so a second catalogue entry inside
    # the search radius is not a second star - it is the same blend measured
    # at another position, through the aperture its own magnitude asks for,
    # and where it is the fainter entry that aperture is the smaller and the
    # photometry the worse. Its file would also collide with the nearer
    # group's whenever the two settle on the same pipeline.
    written = {}

    for tname in sorted(tdists, key=lambda tname: tdists[tname]):
        idx = tnames == tname
        log(f"\nTESS target {tname} at {tdists[tname]:.1f} arcsec")

        for mission in np.unique(res[idx].mission):
            if mission in written:
                log(f"  {mission}: already taken from {written[mission]}, skipping")
                continue

            idx1 = idx & (res.mission == mission)
            tmin = Time(np.min(res.table['t_min'][idx1]), format='mjd')
            tmax = Time(np.max(res.table['t_max'][idx1]), format='mjd')
            log(f"  {mission}: {tmin.datetime.strftime('%Y-%m-%d')} - {tmax.datetime.strftime('%Y-%m-%d')}")

            for prod in res[idx1].table:
                log(f"    {prod['author']:10s} {prod['exptime']} s exp")

            # Write one representative lightcurve per sector
            for author in authors:
                idx2 = idx1 & (res.author == author)
                is_done = False

                for row in res[idx2]:
                    if author in TESS_OWN_READERS:
                        lc = TESS_OWN_READERS[author](
                            row, mast_download_dir(basepath, 'tess'))
                    else:
                        lc = row.download(download_dir=mast_download_dir(basepath, 'tess'))

                    if not lc:
                        continue

                    lc = select_detrended_flux(lc, log, raw=raw_flux)

                    # What the pipeline made of the sector itself, where it
                    # says so - TARS looks for rotation and publishes the
                    # period it found beside the light curve
                    if lc.meta.get('PERIOD'):
                        log(f"    {lc.meta['AUTHOR']} period {lc.meta['PERIOD']:.4f} d, "
                            f"amplitude {lc.meta['PERIOD_AMPLITUDE']:.4f}, "
                            f"S/N {lc.meta['PERIOD_SNR']:.1f}")

                    # Remove time column that cannot be serialized
                    lc1 = lc.to_table()
                    lc1['mjd'] = lc1['time'].mjd
                    lc1['btjd'] = lc1['time'].btjd
                    lc1.remove_column('time')

                    flux = np.ma.filled(np.ma.asarray(lc1['flux'], dtype=float), np.nan)
                    keep = np.ones(len(lc1), dtype=bool)
                    # Not every pipeline reports one - K2SFF publishes
                    # eight columns and no quality among them
                    if 'quality' in lc1.colnames:
                        keep = mission_quality_mask(
                            lc1['quality'], 'TESS',
                            quality_level(config, 'tess'))
                        # What the mask costs, rather than what it marks:
                        # the SPOC pipelines have already emptied the flux
                        # of every cadence they flagged
                        log_quality(log, lc1['quality'], np.isfinite(flux) & ~keep, 'TESS')

                    check_detrending(lc1, keep, log)

                    cadence = row.exptime[0].value
                    lc1, keep, cadence = bin_sector(lc1, keep & np.isfinite(flux), cadence,
                                                    bin_width(config, 'tess'), log)

                    # Plot the lightcurve
                    lcname = f"tess_lc_{lc.meta['SECTOR']}_{lc.meta['AUTHOR']}_{cadence:.0f}.png"
                    with plots.figure_saver(os.path.join(basepath, lcname), figsize=(8, 4), show=show) as fig:
                        ax = fig.add_subplot(1, 1, 1)

                        time = np.asarray(lc1['btjd'], dtype=float)
                        flux = np.ma.filled(np.ma.asarray(lc1['flux'], dtype=float), np.nan)
                        flux = flux/np.nanmedian(flux[keep])
                        flux[~keep] = np.nan

                        ax.axhline(1, ls='--', color='gray', alpha=0.3)
                        ax.plot(*break_at_gaps(time, flux),
                                drawstyle='steps', lw=1)

                        ax.grid(alpha=0.2)

                        ax.set_ylabel('Normalized ' + lc.meta['FLUX_ORIGIN'])
                        ax.set_xlabel('Time - 2457000, BTJD days')
                        ax.set_title(f"{config['target_name']} - TESS Sector {lc.meta['SECTOR']} - {lc.meta['AUTHOR']} - {cadence:.0f} s")

                    votname = os.path.splitext(lcname)[0] + '.vot'
                    txtname = os.path.splitext(lcname)[0] + '.txt'
                    lc1.write(os.path.join(basepath, votname), format='votable', overwrite=True)
                    lc1.write(os.path.join(basepath, txtname), format='ascii.commented_header', overwrite=True)
                    log(f"    Sector lightcurve written to file:{votname}")
                    log(f"    Sector lightcurve written to file:{txtname}")

                    is_done = True
                    break

                if is_done:
                    break

            if is_done:
                written[mission] = tname
