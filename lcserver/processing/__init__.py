"""Processing module for LCServer.

This module contains all processing functions for acquiring lightcurves
from various astronomical surveys.

The module is organized into separate files:
- utils.py: Common utilities (cleanup_paths, print_to_file, etc.)
- info.py: Target info acquisition (coordinates, catalog photometry)
- gaia.py: Gaia DR4 and DR3 XP and RVS spectra and epoch photometry
- ztf.py: ZTF lightcurve acquisition
- asas.py: ASAS-SN lightcurve acquisition
- tess.py: TESS lightcurve acquisition
- dasch.py: DASCH lightcurve acquisition
- applause.py: APPLAUSE lightcurve acquisition
- mmt9.py: Mini-MegaTORTORA lightcurve acquisition
- fram.py: FRAM telescopes lightcurve acquisition
- kolonica.py: Kolonica Observatory lightcurve acquisition
- css.py: Catalina Sky Survey lightcurve acquisition
- kws.py: Kamogata Wide-field Survey lightcurve acquisition
- ptf.py: Palomar Transient Factory lightcurve acquisition
- bgds.py: Bochum Galactic Disk Survey lightcurve acquisition
- wise.py: WISE / NEOWISE infrared epoch photometry
- asas3.py: ASAS-3 lightcurve acquisition
- wasp.py: SuperWASP lightcurve acquisition
- omc.py: INTEGRAL OMC lightcurve acquisition
- nsvs.py: NSVS lightcurve acquisition
- kelt.py: KELT lightcurve acquisition
- ogle.py: OGLE Collection of Variable Stars lightcurve acquisition
- ngts.py: Next Generation Transit Survey lightcurve acquisition
- atlas.py: ATLAS forced photometry, through the server's request queue
- vista.py: VVV (VIRAC2) and VMC near-infrared time series from ESO
- nsc.py: NOIRLab Source Catalog DR2 and DELVE-MC measurements, from Data Lab
- skymapper.py: SkyMapper DR4 detections, from Data Lab
- pgir.py: Palomar Gattini-IR J-band light curves, from Data Lab
- hipparcos.py: Hipparcos epoch photometry acquisition
- iue.py: IUE ultraviolet spectra, from INES
- sdss.py: SDSS optical spectra
- lamost.py: LAMOST DR11 spectra
- apogee.py: APOGEE DR17 near-infrared spectra
- eso.py: reduced spectra from the ESO archive
- iacob.py: continuum normalised spectra of massive OB stars
- desi.py: DESI DR1 spectra
- spherex.py: SPHEREx QR2+QR3 near-infrared spectrophotometry
- sed.py: broadband catalogue photometry from VizieR, as an SED
- kepler.py: Kepler lightcurve acquisition, both the original mission and K2
- corot.py: CoRoT lightcurve acquisition
- combined.py: Combined lightcurve plotting

Sources deliberately not here yet, all of them because they would put real
work on somebody else's machine for every target acquired, rather than
because there is nothing to fetch:

- ZTF forced photometry (IRSA). Deeper at the faint end than the DR light
  curves the ztf source uses, and it gives the non-detections, which matter
  for anything in outburst. Submitted by email and collected later - a queue
  like ATLAS's, but one that answers by email rather than to a task that can
  be asked about, which atlas.py's way of waiting cannot follow.
- gPhoton, for time-resolved GALEX ultraviolet photometry. It builds a light
  curve out of the individual photon events, which is minutes of computation
  per target somebody else pays for, and there is no ultraviolet time domain
  here at all without it.
"""

# astroquery keeps a cache of its own under ~/.astropy/cache, holding pickled
# responses for a week. It is turned off here, before anything can query
# through it, for three reasons:
#
#  - the sources cache their results themselves, per target, under
#    targets/{id}/cache, so it duplicates a layer we already have;
#  - that layer invalidates only when asked to, which is the point of it - and
#    an expiring cache underneath quietly overrode the request, so 'Ignore
#    cache' would delete our copy, re-run the query and be handed a reply up
#    to seven days old;
#  - it writes each response with a plain open() and no rename, so two
#    equal queries running at once - the NSVS field list is the same for
#    every target - can leave a half-written pickle that the next read
#    raises on.
from astroquery import cache_conf
from astroquery import query as astroquery_query

cache_conf.cache_active = False

# astropy writes the TABLEDATA of a VOTable a row at a time into a buffer it
# grows to the next power of two, and then puts a terminating NUL after the
# row - one byte past the end of the buffer whenever the row's text comes out
# at exactly 512, 1024, 2048... characters, as next_power_of_2() returns a
# power of two itself. The byte lands on the heap and the worker crashes later,
# anywhere, as the garbage collector meets what it overwrote: seen as a
# segfault in a third of the TESS runs reading GSFC-ELEANOR-LITE, whose rows
# run to about that length, under PYTHONMALLOC=debug as a bad trailing pad byte
# freed by _write_tabledata. Present in astropy up to 8.0.3 at least
# (io/votable/src/tablewriter.c). The pure Python writer it falls back on
# writes the same bytes, and was measured at a tenth slower.
import astropy.io.votable.tree as _votable_tree

_votable_tree._has_c_tabledata_writer = False

# That switch alone is not enough. astroquery only consults it when the caller
# leaves the flag as None, and Vizier - the one client here that uses this
# cache - passes cache=True from its own method defaults instead. Passing
# cache=False at each call site would not cover it either, as stdpipe queries
# Vizier on our behalf. So the two ends of the cache are stubbed out directly;
# should astroquery ever rename them, this raises on import rather than
# quietly starting to cache again.
assert hasattr(astroquery_query, 'to_cache')
assert hasattr(astroquery_query.AstroQuery, 'from_cache')

astroquery_query.to_cache = lambda response, cache_file: None
astroquery_query.AstroQuery.from_cache = lambda self, cache_location, cache_timeout: None

# Import all utilities
from .utils import (
    SourceError,
    source_failure,
    failure_message,
    parse_votable_lenient,
    fetch_votable,
    cleanup_paths,
    print_to_file,
    pickle_to_file,
    pickle_from_file,
    cached_votable_query,
    log_bands,
    log_conversion,
)

# Import all processing functions
from .info import target_info
from .gaia import target_gaia
from .ztf import target_ztf, gaussian_smoothing
from .asas import target_asas
from .mmt9 import target_mmt9
from .fram import target_fram
from .kolonica import target_kolonica
from .css import target_css
from .kws import target_kws
from .aavso import target_aavso
from .ptf import target_ptf
from .bgds import target_bgds
from .wise import target_wise
from .asas3 import target_asas3
from .wasp import target_wasp
from .omc import target_omc
from .nsvs import target_nsvs
from .kelt import target_kelt
from .ogle import target_ogle
from .ngts import target_ngts
from .atlas import target_atlas
from .catch import target_catch
from .vista import target_vista
from .nsc import target_nsc
from .skymapper import target_skymapper
from .pgir import target_pgir
from .hipparcos import target_hipparcos
from .iue import target_iue
from .sdss import target_sdss
from .lamost import target_lamost
from .apogee import target_apogee
from .eso import target_eso
from .iacob import target_iacob
from .desi import target_desi
from .spherex import target_spherex
from .sed import target_sed
from .kepler import target_kepler
from .corot import target_corot
from .tess import target_tess
from .dasch import target_dasch
from .applause import target_applause
# What the user uploaded, read like the rest
from .uploads import target_uploads
from .combined import target_combined

# Export all functions and utilities
__all__ = [
    # Utilities
    'parse_votable_lenient',
    'fetch_votable',
    'cleanup_paths',
    'print_to_file',
    'pickle_to_file',
    'pickle_from_file',
    'cached_votable_query',
    'gaussian_smoothing',
    # Processing functions
    'target_info',
    'target_ztf',
    'target_asas',
    'target_css',
    'target_kws',
    'target_aavso',
    'target_ptf',
    'target_bgds',
    'target_tess',
    'target_dasch',
    'target_applause',
    'target_mmt9',
    'target_fram',
    'target_kolonica',
    'target_uploads',
    'target_combined',
]
