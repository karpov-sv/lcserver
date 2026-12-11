"""Survey source registry for LCServer.

This module provides the @survey_source decorator for registering data sources.
Survey sources are registered by decorating processing functions in processing.py.

Adding a new survey source requires:
1. Implementing processing function in processing.py
2. Decorating it with @survey_source(...) with metadata
"""

import os
import fnmatch

# Global registry populated by @survey_source decorator
SURVEY_SOURCES = {}


# How a band relates to what the telescope actually measured.
#
#   native      - the measurement as the survey reports it, in its own band.
#                 Always preferred for display, and shown by default.
#   calibrated  - the survey's raw magnitudes sit in a zero point that moves
#                 with the colour of the star (ZTF's per-epoch clrcoeff, the
#                 per-plate colour term of APPLAUSE), so they are only
#                 comparable between epochs after the correction. Shown by
#                 default, as the raw values would be misleading.
#   derived     - obtained from another band through an assumed, constant
#                 colour. Useful for stitching surveys onto one scale, but it
#                 is a model rather than a measurement, so it is hidden until
#                 asked for.
BAND_NATIVE = 'native'
BAND_CALIBRATED = 'calibrated'
BAND_DERIVED = 'derived'

# The kinds a viewer shows unless the user says otherwise
BAND_KINDS_SHOWN = (BAND_NATIVE, BAND_CALIBRATED)


# What a source brings back, and what a run may therefore ask for. The
# catalogue SED counts as spectroscopy: it is assembled out of catalogue
# photometry, but what comes of it is a spectrum, read in the spectral viewer
# and fitted with a model atmosphere, so it belongs with the spectra rather
# than with the lightcurves it is nothing like.
KIND_PHOTOMETRY = 'photometry'
KIND_SPECTROSCOPY = 'spectroscopy'

# Not a source of its own, but a step every run needs whichever kind it asked
# for: the info step, which resolves the coordinates all the rest query by.
# The combined plot is not one of these - it draws the photometry and nothing
# else, so it goes with it and a spectroscopy-only run has no use for it.
KIND_ALWAYS = 'always'

# In the order the page lays them out, and the words it uses for them
KIND_LABELS = {
    KIND_PHOTOMETRY: 'Photometry',
    KIND_SPECTROSCOPY: 'Spectroscopy',
}

# What a run acquires when it is not told otherwise
KINDS_DEFAULT = (KIND_PHOTOMETRY, KIND_SPECTROSCOPY)

# What the About page calls the steps that are not one kind or the other. Not
# in KIND_LABELS, which is what the kind checkboxes are built from and must
# stay two: the info step has a checkbox of its own, as leaving it out of a
# run is not leaving out a kind of data but reusing what it found before.
KIND_ALWAYS_LABEL = 'Identification and reference data'


def band(label, mag, err, kind=BAND_NATIVE, filter_column=None, filter_value=None,
         color=None, note=None, combined=False):
    """One displayable band of a source.

    Parameters
    ----------
    label : str
        Band name, appended to the source name to label the series ('V', 'g').
    mag, err : str
        Columns holding the magnitude and its uncertainty.
    kind : str
        One of BAND_NATIVE, BAND_CALIBRATED, BAND_DERIVED - see above.
    filter_column, filter_value : str, optional
        Column to select this band's rows by, and the value to match. Omitted
        when the whole table belongs to a single band.
    color : str, optional
        Plotly colour. Falls back to the colour of the source.
    note : str, optional
        Short description of where a calibrated or derived band comes from,
        shown to the user next to the series.
    combined : bool, optional
        Whether this band belongs on the combined multi-survey light curve,
        which is drawn on one common g scale. Only bands that are in g - as
        measured, or converted there - set it; a source's own V, or W1, or an
        Ic does not, however good a measurement it is. A source may set it on
        more than one band, where it reaches g by more than one route: ZTF
        contributes both the g it measured and the r it converted.
    """
    return {
        'label': label,
        'mag': mag,
        'err': err,
        'kind': kind,
        'filter_column': filter_column,
        'filter_value': filter_value,
        'color': color,
        'note': note,
        'combined': combined,
    }


def survey_source(
    name,
    short_name,
    state_acquiring,
    state_acquired,
    log_file,
    output_files,
    button_text,
    button_class='btn-primary',
    form_fields=None,
    help_text='',
    order=50,
    # For the About page, which is built out of these rather than out of a
    # written-out list somewhere else: a page listing the archives is only
    # worth having if it cannot fall behind the sources, and it cannot if
    # every source carries its own entry.
    #
    #   about            - what the archive is, in a sentence or two
    #   about_links      - [(label, url), ...]: where it lives, its papers
    #   acknowledgement  - what a paper built on this data has to say. Set
    #                      only where the archive actually asks for one; an
    #                      invented acknowledgement is worse than none.
    about=None,
    about_links=None,
    acknowledgement=None,
    # What the source brings back: photometry, or spectroscopy. The two are
    # acquired together but are wanted apart - a run after a lightcurve has no
    # use for eight archives of spectra, and one after a spectrum none for
    # twenty years of photometry - so a run can ask for either. 'always' is for
    # the steps that are not a source of their own and belong to every run
    # whichever is asked for; the info step is the one of those.
    kind=KIND_PHOTOMETRY,
    # Other kinds of run that want this source too. The page lays a source out
    # under its `kind` alone, but one bringing back both - Gaia, with a light
    # curve and two spectra - belongs in a run after either.
    extra_kinds=None,
    # What the source is here to bring back. A run that ends without any of
    # these found nothing, however cleanly it finished - which is how a step
    # that came back empty is told apart from one that came back with data.
    # Defaults to the lightcurve or the spectra the source declares below;
    # give an empty list where the step is not about acquiring data of its own.
    data_files=None,
    # Lightcurve metadata
    votable_file=None,
    lc_bands=None,        # List of band() entries - what the viewer displays,
                          # and which of them the combined g-band curve is
                          # built from, through band(combined=True). Or a
                          # function of the table read from votable_file,
                          # returning that list, for a source whose bands are
                          # only known once it has written them - the uploads,
                          # one per file and band. Such bands are never
                          # combined.
    lc_mag_column=None,   # Fallback single column, for a source with no bands
    lc_err_column=None,
    lc_filter_column=None,
    lc_flux_column=None,
    lc_quality_column=None,
    lc_color=None,
    lc_mode=None,  # 'magnitude' or 'flux'
    lc_short=False,
    # Flux sources arrive one file per observing segment, which the mission
    # names for itself - a TESS sector, a Kepler quarter, a K2 campaign
    lc_segment_name='Segment',
    # Where one source spans phases that number their segments independently,
    # the letter its filenames carry maps to what that phase calls a segment
    lc_segment_prefixes=None,
    lc_color_palette=None,
    # Where the source comes in the combined light curve, which assigns its
    # colours in this order, if not where `order` puts it. Gaia's light curve
    # was the info step's until DR4 and was coloured last; listed first now, it
    # would recolour every source after it.
    combined_order=None,
    # Spectra, for the spectral viewer. A source writing them says only where
    # they are; what is in them is fixed, and the same for every source:
    #
    #   wavelength   Angstrom
    #   flux         erg/s/cm2/A, a flux per unit wavelength
    #   flux_error   the same, where the survey gives an uncertainty
    #
    # The surveys agree on none of that between them - Gaia XP publishes
    # W/nm/m2 against nanometres, LAMOST and DESI units of 1e-17 erg/s/cm2/A,
    # SPHEREx uJy against microns, which is per unit frequency and so differs
    # in the shape of the curve and not merely its height - so each converts
    # on the way out and the files can be read against each other, and
    # exported, as they stand. See processing/utils.py for the conversion.
    spectrum_files=None,             # glob pattern, one table per spectrum
    # The same, for measurements that are not a curve. SPHEREx builds its
    # spectrum out of several hundred separate exposures, each at one
    # wavelength, and the individual ones are worth seeing about the binned
    # curve - the scatter between them at one wavelength is the target's own
    # variability between visits, which the curve averages away. Drawn as
    # points rather than joined, a line through them being a zigzag and not a
    # spectrum, and normalised with the curve they belong to rather than on
    # their own, so that the two sit on top of each other.
    spectrum_points=None,            # glob pattern, drawn as points
    # Spectra that are there to be reached for rather than read by default.
    # The SED writes both the catalogues it was told to trust and every
    # catalogue at the position; the second is the larger and the noisier, and
    # is worth having without its being the first thing seen.
    spectrum_hidden=None,            # glob pattern, or a list, loaded but unticked
    spectrum_label=None,             # what to call them, if not the short name
    # Where one source publishes a few named spectra rather than many alike -
    # Gaia's XP and RVS - this names each of them. Keyed by the
    # part of the filename the glob stood for, so gaia_xp.txt under
    # 'gaia_*.txt' is looked up as 'xp'. Anything not named here keeps that
    # part of the filename, which is what a source with one spectrum per
    # observation wants. May also be a function of the target folder, giving
    # that dict, where the names are the user's rather than the source's.
    spectrum_labels=None,
    spectrum_color=None,             # a source with one spectrum
    spectrum_palette=None,           # a source with several, told apart by shade
    # Config keys this source writes for others to convert with. A source that
    # provides one runs before the sources that read it, rather than alongside
    # them - see run_target_steps().
    provides_config=None,
    # Sources whose files this one reads. Where both are in a run, this one
    # waits for them rather than racing them, while the rest of the run goes on
    # alongside - the SED, which draws the Gaia XP spectrum, after Gaia.
    after=None,
    # Set where a source deletes what every other source produced, so that
    # their recorded states stop describing anything that is still on disk
    clears_other_sources=False,
    # Set where a source is too slow or too costly to someone else to run for
    # every target - a request on a shared queue rather than a query that
    # answers. Such a source is left out of "Run everything" and runs only
    # from its own button; see get_survey_ids_for_everything().
    manual=False,
    # Template metadata
    template_layout='simple',  # 'simple', 'with_cutout', 'complex', 'custom'
    requires_coordinates=True,  # False for name-based sources like KWS
    declination_min=None,       # Minimum declination (e.g., -30 for APPLAUSE)
    declination_max=None,       # Maximum declination
    show_cutout=False,          # Show HiPS/SkyView cutout image
    cutout_hips=None,           # HiPS survey for cutout: a CDS id, or the base URL of any HiPS.
                                # A step may choose one per target instead, by writing
                                # {source_id}_cutout_hips and _cutout_name into the config
    cutout_name=None,           # Caption for the cutout, for when the HiPS is named by URL
    # Rendering of a single-channel HiPS. Colour HiPS carry their own palette
    # and are left alone, so these default to letting the service decide.
    cutout_cmap=None,           # Matplotlib colormap, e.g. "Blues_r"
    cutout_min_cut=None,        # Low cut, e.g. "2.5%"
    cutout_max_cut=None,        # High cut, e.g. "99.5%"
    cutout_skyview=None,        # SkyView survey for cutout (e.g., "TESS")
    cutout_fov=0.03,            # Field of view for cutout (degrees)
    show_color_mag=False,       # Show color-magnitude diagram
    color_mag_file=None,        # Color-magnitude diagram filename
    main_plot=None,             # Main lightcurve plot (auto-detected if None)
    additional_plots=None,      # Additional plots to display (list or pattern)
    # A template drawn in the source's panel below its form, whether or not
    # the step has run - for a source given its data rather than fetching it,
    # which needs somewhere to be given it
    panel_template=None,
    # Drawn after every group rather than in its kind's, for a section that is
    # not one more archive among the rest - the user's own uploads, which read
    # as an archive's output only to be mistaken for one
    section_last=False,
):
    """
    Decorator to register a survey data source.

    Automatically extracts source_id from function name (target_xxx -> xxx)
    and registers the function in SURVEY_SOURCES.

    Example:
        @survey_source(
            name='ZTF',
            short_name='ZTF',
            state_acquiring='acquiring ZTF lightcurve',
            state_acquired='ZTF lightcurve acquired',
            log_file='ztf.log',
            output_files=['ztf.log', 'ztf_lc.png'],
            button_text='Get ZTF lightcurve',
            help_text='Zwicky Transient Facility',
            order=10,
            # Lightcurve metadata
            votable_file='ztf.vot',
            lc_mag_column='mag_g',
            lc_err_column='magerr',
            lc_filter_column='zg',
            lc_color='#ff7f0e',
            lc_mode='magnitude',
            lc_short=True,
        )
        def target_ztf(config, basepath='.', verbose=None, show=False):
            # processing code
            pass

    Parameters:
    -----------
    name : str
        Full display name (e.g., "Zwicky Transient Facility")
    short_name : str
        Short name for messages (e.g., "ZTF")
    state_acquiring : str
        State while processing (e.g., "acquiring ZTF lightcurve")
    state_acquired : str
        State after success (e.g., "ZTF lightcurve acquired")
    log_file : str
        Log filename (e.g., "ztf.log")
    output_files : list
        Expected output files (e.g., ["ztf.log", "ztf_lc.png"])
    button_text : str
        Button label (e.g., "Get ZTF lightcurve")
    button_class : str, optional
        Bootstrap button class (default: "btn-primary")
    form_fields : dict, optional
        Custom form fields (default: {})
    help_text : str, optional
        Brief description (default: "")
    order : int, optional
        Display order (default: 50)
    votable_file : str, optional
        VOTable filename or pattern (e.g., 'ztf.vot' or 'tess_lc_*.vot')
    lc_bands : list, optional
        Bands the light curve viewer offers for this source, as band() entries.
        A source keeps every band it measures, so that the original photometry
        stays reachable; conversions between bands are additional entries of
        kind BAND_DERIVED rather than replacements. The entries carrying
        combined=True are what the combined multi-survey curve draws.
    lc_mag_column : str, optional
        Single magnitude column, for a source that declares no bands at all -
        get_source_bands() makes one band of it. Both display and the combined
        curve go through lc_bands otherwise. (default: None)
    lc_err_column : str, optional
        Column name for error (default: None)
    lc_filter_column : str, optional
        Column name for filter/band (default: None)
    lc_flux_column : str, optional
        Column name for flux (default: None)
    lc_quality_column : str, optional
        Column name for quality flags (default: None)
    lc_color : str, optional
        Plotly display color (default: None)
    lc_mode : str, optional
        'magnitude' or 'flux' (default: None)
    lc_short : bool, optional
        Include in short lightcurves (default: False)
    """
    def decorator(func):
        # Extract source_id from function name (target_xxx -> xxx)
        func_name = func.__name__
        if not func_name.startswith('target_'):
            raise ValueError(f"Survey source function must be named 'target_xxx', got '{func_name}'")

        source_id = func_name.replace('target_', '')

        # Build registry entry
        SURVEY_SOURCES[source_id] = {
            'name': name,
            'short_name': short_name,
            'processing_function': func_name,
            'state_acquiring': state_acquiring,
            'state_acquired': state_acquired,
            'log_file': log_file,
            'output_files': output_files,
            'button_text': button_text,
            'button_class': button_class,
            'form_fields': form_fields or {},
            'help_text': help_text,
            'order': order,
            'kind': kind,
            'extra_kinds': list(extra_kinds or []),
            # What the page badges the section with besides its own kind
            'extra_kind_labels': [KIND_LABELS[_] for _ in extra_kinds or []],
            'about': about,
            'about_links': about_links or [],
            'acknowledgement': acknowledgement,
            'data_files': data_files,
            # Lightcurve metadata
            'votable_file': votable_file,
            'lc_bands': lc_bands or [],
            'lc_mag_column': lc_mag_column,
            'lc_err_column': lc_err_column,
            'lc_filter_column': lc_filter_column,
            'lc_flux_column': lc_flux_column,
            'lc_quality_column': lc_quality_column,
            'lc_color': lc_color,
            'lc_mode': lc_mode,
            'lc_short': lc_short,
            'lc_segment_name': lc_segment_name,
            'lc_segment_prefixes': lc_segment_prefixes or {},
            'lc_color_palette': lc_color_palette,
            'combined_order': combined_order,
            'spectrum_files': spectrum_files,
            'spectrum_points': spectrum_points,
            'spectrum_hidden': spectrum_hidden,
            'spectrum_label': spectrum_label,
            'spectrum_labels': spectrum_labels or {},
            'spectrum_color': spectrum_color,
            'spectrum_palette': spectrum_palette,
            'provides_config': provides_config or [],
            'after': list(after or []),
            'clears_other_sources': clears_other_sources,
            'manual': manual,
            # Template metadata
            'template_layout': template_layout,
            'requires_coordinates': requires_coordinates,
            'declination_min': declination_min,
            'declination_max': declination_max,
            'show_cutout': show_cutout,
            'cutout_hips': cutout_hips,
            'cutout_name': cutout_name,
            'cutout_cmap': cutout_cmap,
            'cutout_min_cut': cutout_min_cut,
            'cutout_max_cut': cutout_max_cut,
            'cutout_skyview': cutout_skyview,
            'cutout_fov': cutout_fov,
            'show_color_mag': show_color_mag,
            'color_mag_file': color_mag_file,
            'main_plot': main_plot or f'{source_id}_lc.png',  # Auto-detect main plot
            'additional_plots': additional_plots or [],
            'panel_template': panel_template,
            'section_last': section_last,
        }

        # Return function unchanged
        return func

    return decorator


def get_survey_source(source_id):
    """Get survey metadata by ID."""
    return SURVEY_SOURCES.get(source_id)


def get_all_survey_sources():
    """Get all survey sources sorted by order."""
    return dict(sorted(SURVEY_SOURCES.items(), key=lambda x: x[1]['order']))


def get_about_entries():
    """The archives this server fetches from, for the About page.

    One entry per source that says anything about itself, in the two groups
    the target page uses and in registry order within each. A source with no
    `about` is left out rather than listed blank: the page is a description of
    the archives, and an entry saying only a name describes nothing.

    Sources with no processing function are in it if they describe themselves.
    Pan-STARRS is fetched by the info step rather than by one of its own, and a page listing where the data comes from would be wrong to
    leave them out on a distinction the reader cannot see.
    """
    groups = []

    # The info step first: what it queries is what everything after it is
    # matched against, so it belongs at the top rather than under a kind
    labels = dict({KIND_ALWAYS: KIND_ALWAYS_LABEL}, **KIND_LABELS)

    for kind, label in labels.items():
        entries = [
            dict(v, source_id=k) for k, v in get_all_survey_sources().items()
            if v['kind'] == kind and v.get('about')
        ]

        if entries:
            groups.append({'kind': kind, 'label': label, 'entries': entries})

    return groups


def get_survey_groups(skip=('info',)):
    """The sources a target page lays out, in their two groups.

    Returns one entry per kind, in the order KIND_LABELS gives, as
    ``{'kind', 'label', 'sources'}`` with sources as (source_id, config) pairs
    in registry order. KIND_ALWAYS has no group of its own - the info step is
    the whole of it, and the page draws that itself - and neither has a kind
    with nothing in it.

    The combined plot ends the photometry rather than the page, which is where
    grouping puts it: it is a summary of the photometry above it, and it read
    oddly below eight archives of spectra it has nothing to do with.

    Deliberately not the order get_all_survey_sources() returns. That one is
    what the combined figure assigns its colours by, and a source's colour is
    meant to hold still from one target to the next.
    """
    groups = []

    shown = [(k, v) for k, v in get_all_survey_sources().items()
             if v.get('processing_function') is not None and k not in skip]

    for kind, label in KIND_LABELS.items():
        sources = [(k, v) for k, v in shown
                   if v['kind'] == kind and not v.get('section_last')]

        if sources:
            groups.append({'kind': kind, 'label': label, 'sources': sources})

    # The sections asked to come last, each a group of its own so that the
    # contents list rules a line above it, and badged with its own kind
    for k, v in shown:
        if v.get('section_last'):
            groups.append({'kind': k, 'label': KIND_LABELS.get(v['kind'], ''),
                           'sources': [(k, v)]})

    return groups


def register_lightcurve_source(
    source_id,
    name,
    short_name,
    votable_file,
    lc_bands=None,
    lc_mag_column='mag_g',
    lc_err_column='magerr',
    lc_filter_column=None,
    lc_flux_column=None,
    lc_quality_column=None,
    lc_color='#000000',
    lc_mode='magnitude',
    lc_short=False,
    about=None,
    about_links=None,
    acknowledgement=None,
):
    """
    Register a lightcurve-only source (no processing function).

    Use this for sources where lightcurve data exists (e.g., from manual upload
    or external process) but there's no automated acquisition function.

    These sources will:
    - Appear in the lightcurve viewer
    - Be included in combined lightcurve plots
    - Be excluded from "Acquire Everything" batch operations

    Example:
        register_lightcurve_source(
            source_id='ps1',
            name='Pan-STARRS',
            short_name='Pan-STARRS',
            votable_file='ps1.vot',
            lc_mag_column='mag_g',
            lc_err_column='magerr',
            lc_filter_column='g',
            lc_color='#2ca02c',
            lc_mode='magnitude',
            lc_short=True,
        )

    Parameters:
    -----------
    source_id : str
        Source identifier (e.g., 'ps1', 'gaia')
    name : str
        Full display name (e.g., "Pan-STARRS")
    short_name : str
        Short name for displays (e.g., "Pan-STARRS")
    votable_file : str
        VOTable filename or pattern (e.g., 'ps1.vot' or 'ps1_*.vot')
    lc_mag_column : str, optional
        Column name for magnitude (default: 'mag_g')
    lc_err_column : str, optional
        Column name for error (default: 'magerr')
    lc_filter_column : str, optional
        Column name for filter/band (default: None)
    lc_flux_column : str, optional
        Column name for flux (default: None)
    lc_quality_column : str, optional
        Column name for quality flags (default: None)
    lc_color : str, optional
        Plotly display color (default: '#000000')
    lc_mode : str, optional
        'magnitude' or 'flux' (default: 'magnitude')
    lc_short : bool, optional
        Include in short lightcurves (default: False)
    """
    SURVEY_SOURCES[source_id] = {
        'name': name,
        'short_name': short_name,
        'processing_function': None,  # No processing function
        'state_acquiring': None,
        'state_acquired': None,
        'log_file': None,
        'output_files': [],
        'lc_bands': lc_bands or [],
        'button_text': None,
        'button_class': None,
        'form_fields': {},
        'help_text': '',
        'order': 999,  # Sort to end
        # A lightcurve is what these are for, whoever wrote it
        'kind': KIND_PHOTOMETRY,
        'about': about,
        'about_links': about_links or [],
        'acknowledgement': acknowledgement,
        # Lightcurve metadata
        'votable_file': votable_file,
        'lc_mag_column': lc_mag_column,
        'lc_err_column': lc_err_column,
        'lc_filter_column': lc_filter_column,
        'lc_flux_column': lc_flux_column,
        'lc_quality_column': lc_quality_column,
        'lc_color': lc_color,
        'lc_mode': lc_mode,
        'lc_short': lc_short,
    }


def get_survey_ids_for_everything(kinds=None, info=True):
    """Get list of survey IDs for 'everything' batch operation.

    ``kinds`` is which of KIND_PHOTOMETRY and KIND_SPECTROSCOPY the run is to
    acquire, and defaults to both. The steps marked KIND_ALWAYS are in it
    whatever is asked for - the info step resolves the coordinates every source
    queries by - unless ``info`` is False, for a run on what an earlier info
    step resolved. Asking for neither kind leaves the info step alone, if it
    is asked for, and otherwise there is nothing to run.

    Sources declared manual are never in it, whatever the kind: they are run
    one at a time, by someone who asked for that source in particular.
    """
    kinds = set(kinds if kinds is not None else KINDS_DEFAULT)

    def wanted(k):
        entry = SURVEY_SOURCES[k]
        return (entry.get('processing_function') is not None
                and not entry.get('manual')
                and (entry['kind'] in kinds | {KIND_ALWAYS}
                     or kinds & set(entry.get('extra_kinds') or ())))

    if not kinds:
        return ['info'] if info else []

    # Exclude 'info' and 'combined' initially, add them at start/end
    # Also exclude sources without processing functions (lightcurve-only sources)
    surveys = [
        k for k in SURVEY_SOURCES.keys()
        if k not in ['info', 'combined'] and wanted(k)
    ]
    surveys = sorted(surveys, key=lambda k: SURVEY_SOURCES[k]['order'])

    return ((['info'] if info else []) + surveys
            + (['combined'] if wanted('combined') else []))


# Colours for the combined light curve, as (darker, lighter) pairs - one pair
# per source, the darker for the band it reaches g by first and the lighter for
# a second route to the same place, so that ZTF's measured g and its converted
# r read as one survey seen twice rather than as two.
#
# The combined figure cannot use the colours the bands declare for themselves.
# Those are picked per source, to tell one source's bands apart in the viewer,
# and shades of one hue serve that well; here every source appears at once and
# only its g band does, so the shades collide across sources instead. Assigned
# by position in the registry, so that a source keeps its colour between the
# short figure and the long one, and between one target and the next.
COMBINED_COLOR_PAIRS = [
    ('#1f77b4', '#aec7e8'), ('#ff7f0e', '#ffbb78'), ('#2ca02c', '#98df8a'),
    ('#d62728', '#ff9896'), ('#9467bd', '#c5b0d5'), ('#8c564b', '#c49c94'),
    ('#e377c2', '#f7b6d2'), ('#7f7f7f', '#c7c7c7'), ('#bcbd22', '#dbdb8d'),
    ('#17becf', '#9edae5'), ('#393b79', '#6b6ecf'), ('#637939', '#b5cf6b'),
    ('#8c6d31', '#e7ba52'), ('#843c39', '#d6616b'), ('#7b4173', '#ce6dbd'),
]


def get_combined_series(short=False):
    """The series the combined light curve draws, in registry order.

    One entry per band a source has marked as belonging on the common g scale,
    rather than one per source. That distinction is the whole point: a source
    reaching g by two routes contributes both - ZTF its measured g and its r
    converted through the colour it measured itself - and a source with
    nothing in g contributes none, which is how WISE's W1 and KWS's Ic stay
    off an axis they would only mislead on.

    Each entry says which rows to take as well as which column, so that a
    table holding several bands at once gives up only the rows the band was
    measured in.
    """
    series = []
    nsources = 0

    ordered = sorted(SURVEY_SOURCES.items(),
                     key=lambda x: x[1].get('combined_order') or x[1]['order'])

    for source_id, config in ordered:
        if not config.get('votable_file'):
            continue

        bands = config.get('lc_bands') or []
        # Bands read off the source's own file are never on the common scale
        bands = [b for b in bands if b.get('combined')] if not callable(bands) else []
        if not bands:
            continue

        # Counted whether or not this source is drawn, so that dropping to the
        # short figure does not recolour the sources that remain
        pair = COMBINED_COLOR_PAIRS[nsources % len(COMBINED_COLOR_PAIRS)]
        nsources += 1

        if short and not config.get('lc_short'):
            continue

        for i, b in enumerate(bands):
            series.append({
                'source_id': source_id,
                'name': config['short_name'],
                'filename': config['votable_file'],
                'label': f"{config['short_name']} {b['label']}".strip(),
                'mag': b['mag'],
                'err': b['err'],
                'filter_column': b.get('filter_column'),
                'filter_value': b.get('filter_value'),
                'color': pair[min(i, len(pair) - 1)],
                'kind': b['kind'],
            })

    return series


def get_output_files(source_id):
    """Get list of output files for a survey source from registry."""
    config = SURVEY_SOURCES.get(source_id)

    files = config.get('output_files', []) if config else []
    # Also .txt versions of .vot files
    txt_files = [p.replace('.vot', '.txt') for p in files if '.vot' in p]

    return files + txt_files


def get_data_files(source_id):
    """The patterns a source's own data lands in, as globs.

    What it declared, or else the lightcurve or the spectra it is registered
    with, or else its main plot - the last being all a source like Combined
    leaves behind. An empty list means the step brings back no data of its
    own, and so can never be said to have come back without any.
    """
    config = SURVEY_SOURCES.get(source_id) or {}

    if config.get('data_files') is not None:
        files = config['data_files']
    else:
        # spectrum_points before main_plot, so that a source publishing only
        # measurements - an SED merged out of catalogues has no curve to draw
        # - is still judged by its data rather than by whether a picture of it
        # came out
        files = (config.get('votable_file') or config.get('spectrum_files')
                 or config.get('spectrum_points') or config.get('main_plot')
                 or [])

    return [files] if isinstance(files, str) else list(files)


def source_has_data(source_id, files):
    """Whether a source's data is among the file names given."""
    patterns = get_data_files(source_id)

    if not patterns:
        return True

    return any(fnmatch.filter(files, _) for _ in patterns)


def get_source_states(target):
    """How every source stands, with the empty-handed ones told apart.

    A source that ran cleanly and found nothing is recorded as done - nothing
    went wrong, there was simply nothing there - so the two are separated here,
    by what the source left on disk, rather than stored. That way it holds for
    the targets acquired before this was drawn, and stops holding if the files
    are cleaned out from under it.
    """
    states = dict(target.source_states or {})

    try:
        files = os.listdir(target.path())
    except OSError:
        return states

    return {source_id: ('empty' if state == 'done'
                        and not source_has_data(source_id, files) else state)
            for source_id, state in states.items()}


def get_cache_files():
    """Get list of cache files/patterns used by all surveys.

    Cache files live in targets/{id}/cache/ directory and are shared
    across processing runs. Returns glob patterns to match cache files.
    """
    cache_patterns = [
        # Glob patterns for coordinate/name-based cache files
        'cache/*.vot',
        # the DataLink's archives of many tables - Gaia's epoch RVS spectra
        'cache/*.zip',
        # lightkurve downloads, a directory per source
        'cache/mast_*',
    ]

    return cache_patterns


def get_all_output_files(cache=False):
    """Get all output files from all survey sources, and optionally a cache.

    Used by info step to clean up everything when re-run.
    Includes all output files from all sources plus cache files.
    """
    all_files = []

    # Add all output files from all sources
    for source_id, config in SURVEY_SOURCES.items():
        all_files.extend(config.get('output_files', []))

    if cache:
        # Add cache files
        all_files.extend(get_cache_files())

    # Add info-specific files not in output_files
    all_files.extend(['galaxy_map.png'])

    return all_files


def get_source_bands(config, table=None):
    """Bands a source publishes, for display.

    Sources that have not declared any fall back to the single column the
    combined light curve is built from, which reproduces the earlier
    behaviour of showing one series per source. A source whose bands depend
    on what it wrote is asked with the table it wrote; without one it has
    none.
    """
    bands = config.get('lc_bands')
    if callable(bands):
        return bands(table) if table is not None else []
    if bands:
        return bands

    mag = config.get('lc_mag_column')
    err = config.get('lc_err_column')
    if not mag or not err:
        return []

    return [band('', mag, err, BAND_NATIVE, color=config.get('lc_color'))]


# Cache filenames are built by the processing modules from a source-specific
# prefix; this maps them back, so that a cache entry can be shown next to the
# survey it belongs to. Longest prefix wins.
CACHE_PREFIXES = {
    'asas_': 'asas',
    'applause_': 'applause',
    'css_': 'css',
    'dasch_': 'dasch',
    'kws_': 'kws',
    'mmt9_': 'mmt9',
    'fram_': 'fram',
    'ptf_': 'ptf',
    'bgds_': 'bgds',
    'ztf_raw_': 'ztf',
    'wise_': 'wise',
    'asas3_': 'asas3',
    'wasp_': 'wasp',
    'omc_': 'omc',
    'nsvs_': 'nsvs',
    'kelt_': 'kelt',
    'hipparcos_': 'hipparcos',
    'sdss_': 'sdss',
    'lamost_': 'lamost',
    'apogee_': 'apogee',
    'eso_': 'eso',
    'desi_': 'desi',
    'spherex_': 'spherex',
    'sed_': 'sed',
    # Everything the info step collects
    'simbad_': 'info',
    'gaiadr3_phot_': 'info',
    'gaiadr3_dist_': 'info',
    'gaiadr3_params_': 'info',
    'gaiadr4_': 'info',
    'gaiadr3syn_': 'info',
    'ps1_': 'info',
    'dust_': 'info',
    'dustext_': 'info',
    'skymapper_': 'info',
    # Not the info step's: Gaia's light curve and spectra, DR4 and DR3
    'gaiaxp_': 'gaia',
    'gaiarvs_': 'gaia',
    'gaiadr3_epphot_': 'gaia',
    'gaiadr4_avail_': 'gaia',
    'gaiadr4_xp_': 'gaia',
    'gaiadr4_rvs_': 'gaia',
    'gaiadr4_epphot_': 'gaia',
    'gaiadr4_rvsepoch_': 'gaia',
    # Not the info step's: the SkyMapper light curve
    'skymapper_lc_': 'skymapper',
    # What MAST was asked for, and what it sent back: the product search of
    # each, and the downloads themselves in a directory per source
    'tess_search_': 'tess',
    'kepler_search_': 'kepler',
    'corot_': 'corot',
    'mast_tess': 'tess',
    'mast_kepler': 'kepler',
}


def cache_source_for(name):
    """Which source a cache entry belongs to, or None if it is unrecognized."""
    for prefix in sorted(CACHE_PREFIXES, key=len, reverse=True):
        if name.startswith(prefix):
            return CACHE_PREFIXES[prefix]

    # Older entries were named after the source alone, with no coordinates
    stem = name.split('.')[0].split('_')[0]
    if stem in SURVEY_SOURCES:
        return stem

    return None

