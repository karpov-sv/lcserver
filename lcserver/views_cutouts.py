"""Standalone multi-wavelength cutout previewer.

Adapted from the cutouts section of the crossmatch web app. Deliberately
outside the target processing loop: the positions are resolved on the fly, and
the images themselves are fetched by the browser straight from the image
services, so the page needs neither a database entry, nor a Celery worker, nor
a logged-in user.
"""

from django.http import Http404
from django.template.response import TemplateResponse
from django.core.cache import cache
from django.shortcuts import redirect
from django.urls import reverse

from collections import OrderedDict
from urllib.parse import urlencode
import hashlib

import numpy as np
from astropy.table import Table

from .processing import cds


HIPS_SERVICE = 'https://alasky.u-strasbg.fr/hips-image-services/hips2fits'
SKYVIEW_SERVICE = 'https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl'
SDSS_SERVICE = 'https://skyserver.sdss.org/dr18/SkyserverWS/ImgCutout/getjpeg'
PS1_FILENAMES_SERVICE = 'https://ps1images.stsci.edu/cgi-bin/ps1filenames.py'
PS1_CUTOUT_SERVICE = 'https://ps1images.stsci.edu/cgi-bin/fitscut.cgi'

# Where the name on a cutout leads - the same position, at whoever made the
# image. Anything on a HiPS goes to Aladin Lite, which will show any of them
# without our having to know where the tiles are actually kept
ALADIN_SERVICE = 'https://aladin.cds.unistra.fr/AladinLite/'
SDSS_NAVIGATE_SERVICE = 'https://skyserver.sdss.org/dr18/VisualTools/navi'
PS1_PAGE_SERVICE = 'https://ps1images.stsci.edu/cgi-bin/ps1cutouts'

# Size of the images requested from the services, in pixels - the first is what
# the page displays, the second what the click-to-enlarge popup loads
CUTOUT_SIZE = 256
CUTOUT_SIZE_LARGE = 768

# Positions are resolved one network request at a time, so the list a single
# request may ask for is bounded
MAX_POSITIONS = 50

# Where the last survey selection and size are kept, so that the page comes
# back the way it was left - the same way the page width is remembered. The
# values are joined with a bar rather than a comma, which a cookie may only
# carry quoted
SELECTION_COOKIE = 'cutout_surveys'
FOV_COOKIE = 'cutout_fov'
COOKIE_AGE = 365 * 24 * 3600

# Field of view limits and default, degrees
FOV_MIN = 1 / 3600
FOV_MAX = 10
FOV_DEFAULT = 3
FOV_UNITS_DEFAULT = 'arcmin'

UNITS = OrderedDict([
    ('deg', 1),
    ('arcmin', 60),
    ('arcsec', 3600),
])

# Wavelength ranges the surveys are shown in, in the order the page lists them
CUTOUT_GROUPS = OrderedDict([
    ('uv', 'Ultraviolet'),
    ('optical', 'Optical'),
    ('halpha', 'Halpha'),
    ('ir', 'Infrared'),
])

# The surveys offered on the page. Every entry with a 'hips' key is served by
# the CDS hips2fits service and needs nothing else; the rest are special-cased
# in get_cutout(). 'mono' marks a single-channel HiPS, which is the only case
# where the colormap and the cuts mean anything - colour HiPS carry their own
# palette and are left alone.
CUTOUT_SURVEYS = OrderedDict([
    ('galex', {'name': 'GALEX', 'group': 'uv', 'hips': 'CDS/P/GALEXGR6/AIS/color', 'default': True}),
    ('galex_nuv', {'name': 'GALEX NUV', 'group': 'uv', 'skyview': 'galex near uv'}),
    ('galex_fuv', {'name': 'GALEX FUV', 'group': 'uv', 'skyview': 'galex far uv'}),

    ('dss2', {'name': 'DSS2', 'group': 'optical', 'hips': 'CDS/P/DSS2/color', 'default': True}),

    ('sdss', {'name': 'SDSS DR18', 'group': 'optical', 'default': False}),

    ('panstarrs', {'name': 'PanSTARRS', 'group': 'optical', 'hips': 'CDS/P/PanSTARRS/DR1/color-i-r-g', 'default': True}),
    ('ps1', {'name': 'PanSTARRS (STScI)', 'group': 'optical'}),

    ('ls10', {'name': 'DESI Legacy Surveys DR10', 'group': 'optical', 'hips': 'CDS/P/DESI-Legacy-Surveys/DR10/color', 'default': True}),

    ('ztf', {'name': 'ZTF DR7', 'group': 'optical', 'hips': 'CDS/P/ZTF/DR7/color', 'default': False}),

    ('skymapper', {'name': 'SkyMapper DR4', 'group': 'optical', 'hips': 'CDS/P/Skymapper/DR4/color', 'default': True}),

    ('mmt9', {'name': 'Mini-MegaTORTORA', 'group': 'optical', 'hips': 'http://survey.favor2.info/favor2/hips/', 'mono': True}),

    ('iphas_halpha', {'name': 'IPHAS Halpha', 'group': 'halpha', 'hips': 'CDS/P/IPHAS/DR2/halpha', 'mono': True}),
    ('vphas_halpha', {'name': 'VPHAS Halpha', 'group': 'halpha', 'hips': 'CDS/P/VPHAS/DR4/Halpha', 'mono': True}),

    ('vtss_halpha', {'name': 'VTSS Halpha', 'group': 'halpha', 'hips': 'CDS/P/VTSS/Ha', 'mono': True}),
    ('shassa_halpha', {'name': 'SHASSA Halpha', 'group': 'halpha', 'hips': 'CDS/P/SHASSA/H', 'mono': True}),
    ('shs_halpha', {'name': 'SHS Halpha', 'group': 'halpha', 'hips': 'CDS/P/SHS', 'mono': True}),

    ('nsns_halpha', {'name': 'NSNS Halpha', 'group': 'halpha', 'hips': 'simg.de/P/NSNS/DR0_2/halpha', 'mono': True, 'default': True}),
    ('nsns_color', {'name': 'NSNS [OIII] + H-alpha + [SII]', 'group': 'halpha', 'hips': 'simg.de/P/NSNS/DR0_2/ohs8'}),

    ('spherex', {'name': 'SPHEREx QR2 Color', 'group': 'ir', 'hips': 'CDS/P/SPHEREx/QR2/color'}),

    ('wise', {'name': 'allWISE Color', 'group': 'ir', 'hips': 'CDS/P/allWISE/color', 'default': True}),
    ('wise_w1', {'name': 'WISE 3.4um', 'group': 'ir', 'hips': 'CDS/P/allWISE/W1', 'mono': True}),
    ('wise_w2', {'name': 'WISE 4.6um', 'group': 'ir', 'hips': 'CDS/P/allWISE/W2', 'mono': True}),
    ('wise_w3', {'name': 'WISE 12um', 'group': 'ir', 'hips': 'CDS/P/allWISE/W3', 'mono': True}),
    ('wise_w4', {'name': 'WISE 22um', 'group': 'ir', 'hips': 'CDS/P/allWISE/W4', 'mono': True}),

    ('glimpse360', {'name': 'GLIMPSE360', 'group': 'ir', 'hips': 'IPAC/P/GLIMPSE360'}),
    ('spitzer', {'name': 'Spitzer Color (3.6+4.5+8 µm)', 'group': 'ir', 'hips': 'CDS/P/SPITZER/color'}),

    ('herschel_pacs', {'name': 'HERSCHEL PACS Color', 'group': 'ir', 'hips': 'ESAVO/P/HERSCHEL/PACS-color'}),

    ('herschel_spire', {'name': 'HERSCHEL SPIRE Color', 'group': 'ir', 'hips': 'ESAVO/P/HERSCHEL/SPIRE-color'}),
])


def get_survey_groups():
    """The surveys as the page shows them - split into wavelength sections.

    The sections come out in the order CUTOUT_GROUPS lists them, and a survey
    belonging to no section of its own still gets one, so that adding a survey
    can never drop it from the form.
    """
    groups = OrderedDict()

    for gid, name in CUTOUT_GROUPS.items():
        groups[gid] = {'id': gid, 'name': name, 'surveys': []}

    for sid, survey in CUTOUT_SURVEYS.items():
        gid = survey.get('group', 'other')

        if gid not in groups:
            groups[gid] = {'id': gid, 'name': CUTOUT_GROUPS.get(gid, gid.title()), 'surveys': []}

        groups[gid]['surveys'].append(dict(survey, id=sid))

    return [_ for _ in groups.values() if _['surveys']]


def hips_url(survey, ra, dec, fov, size, format='jpg'):
    """URL of a hips2fits cutout, as an image or as the FITS behind it."""
    params = {
        'hips': survey['hips'],
        'ra': ra,
        'dec': dec,
        'width': size,
        'height': size,
        'fov': fov,
        'projection': 'TAN',
        'coordsys': 'icrs',
        'rotation_angle': 0.0,
        'format': format,
    }

    if format != 'fits' and survey.get('mono'):
        params.update({
            'stretch': survey.get('stretch', 'linear'),
            'cmap': survey.get('cmap', 'viridis'),
            'min_cut': survey.get('min_cut', '0.5%'),
            'max_cut': survey.get('max_cut', '99.5%'),
        })

    return HIPS_SERVICE + '?' + urlencode(params)


def skyview_url(survey, ra, dec, fov, size, format='GIF'):
    """URL of a SkyView cutout - as an image, as the FITS behind it, or, asked
    for no format at all, as SkyView's own page for the very same query."""
    params = {
        'Position': '%s,%s' % (ra, dec),
        'Size': fov,
        'Pixels': size,
        'Survey': survey['skyview'],
    }

    if format:
        params['Return'] = format

    if format != 'FITS':
        params['LUT'] = 'colortables/blue-white.bin'
        params['scaling'] = 'histeq'

    return SKYVIEW_SERVICE + '?' + urlencode(params)


def sdss_url(ra, dec, fov, size):
    """URL of an SDSS SkyServer colour cutout. The service is scale driven, so
    the field of view is what fixes the pixel scale."""
    return SDSS_SERVICE + '?' + urlencode({
        'ra': ra,
        'dec': dec,
        'width': size,
        'height': size,
        'scale': fov * 3600 / size,
    })


def aladin_url(hips, ra, dec, fov):
    """The position in Aladin Lite, showing the same HiPS.

    These are the parameters Aladin Lite writes into its own address bar when
    it shares a view, and they take a HiPS by id or by URL alike - so nothing
    here needs to know where any of the tiles are actually served from.
    """
    return ALADIN_SERVICE + '?' + urlencode({
        'target': '%.6f %+.6f' % (ra, dec),
        'fov': fov,
        'survey': hips,
    })


def sdss_navigate_url(ra, dec, fov, size):
    """The position in the SkyServer Navigate tool, at the scale shown here."""
    return SDSS_NAVIGATE_SERVICE + '?' + urlencode({
        'ra': ra,
        'dec': dec,
        'scale': fov * 3600 / size,
    })


def ps1_page_url(ra, dec, fov):
    """The position on the Pan-STARRS cutout page the image itself comes from."""
    return PS1_PAGE_SERVICE + '?' + urlencode({
        'pos': '%.6f %+.6f' % (ra, dec),
        'filter': 'color',
        'filetypes': 'stack',
        'size': min(int(fov * 3600 / 0.25), 6000),
        'autoscale': 99.5,
    })


def get_cutout(sid, ra, dec, fov):
    """Everything the page needs in order to show one survey at one position:
    the thumbnail, the larger version the popup loads, the FITS if the service
    has one, and where the name of the survey leads."""
    survey = CUTOUT_SURVEYS.get(sid)

    if survey is None:
        return None

    cutout = {'id': sid, 'name': survey['name']}

    if survey.get('hips'):
        cutout['url'] = hips_url(survey, ra, dec, fov, CUTOUT_SIZE)
        cutout['url_large'] = hips_url(survey, ra, dec, fov, CUTOUT_SIZE_LARGE)
        cutout['fits'] = hips_url(survey, ra, dec, fov, CUTOUT_SIZE_LARGE, format='fits')
        cutout['link'] = aladin_url(survey['hips'], ra, dec, fov)
        cutout['link_name'] = 'Aladin Lite'
        # Sky the survey never saw comes back as a perfectly uniform tile, and
        # hips2fits sends the CORS headers that let the page notice as much
        cutout['cors'] = True

    elif survey.get('skyview'):
        cutout['url'] = skyview_url(survey, ra, dec, fov, CUTOUT_SIZE)
        cutout['url_large'] = skyview_url(survey, ra, dec, fov, CUTOUT_SIZE_LARGE)
        cutout['fits'] = skyview_url(survey, ra, dec, fov, CUTOUT_SIZE_LARGE, format='FITS')
        # The same query on SkyView's own pages, which is what it answers with
        # when it is asked for no particular format
        cutout['link'] = skyview_url(survey, ra, dec, fov, CUTOUT_SIZE_LARGE, format=None)
        cutout['link_name'] = 'SkyView'

    elif sid == 'sdss':
        cutout['url'] = sdss_url(ra, dec, fov, CUTOUT_SIZE)
        cutout['url_large'] = sdss_url(ra, dec, fov, CUTOUT_SIZE_LARGE)
        cutout['link'] = sdss_navigate_url(ra, dec, fov, CUTOUT_SIZE)
        cutout['link_name'] = 'SkyServer Navigate'

    elif sid == 'ps1':
        # The image URL cannot be built without asking the archive which plates
        # cover the position, so it is deferred to a view of our own
        params = {'ra': ra, 'dec': dec, 'fov': fov}
        cutout['url'] = reverse('cutouts_ps1') + '?' + urlencode(dict(params, size=CUTOUT_SIZE))
        cutout['url_large'] = reverse('cutouts_ps1') + '?' + urlencode(dict(params, size=CUTOUT_SIZE_LARGE))
        cutout['link'] = ps1_page_url(ra, dec, fov)
        cutout['link_name'] = 'the Pan-STARRS cutout service'

    else:
        return None

    return cutout


def ps1_url(ra, dec, fov, size):
    """Colour cutout from the Pan-STARRS image service at STScI.

    Unlike everything else on the page this needs a query of its own first, to
    learn the names of the images covering the position.
    """
    # The service works in its native 0.25 arcsec pixels, and refuses anything
    # larger than 6000 of them
    size_px = min(int(fov * 3600 / 0.25), 6000)

    table = Table.read(PS1_FILENAMES_SERVICE + '?' + urlencode({
        'ra': ra, 'dec': dec, 'size': size_px, 'format': 'fits', 'filters': 'grizy',
    }), format='ascii')

    if not len(table):
        return None

    # Sort the filters from red to blue, then keep three of them for the channels
    table = table[np.argsort(['yzirg'.find(_) for _ in table['filter']])]

    if len(table) > 3:
        table = table[[0, len(table) // 2, len(table) - 1]]
    elif len(table) < 3:
        return None

    params = {'ra': ra, 'dec': dec, 'size': size_px, 'format': 'jpg', 'output_size': size}
    params.update({_: table['filename'][i] for i, _ in enumerate(['red', 'green', 'blue'])})

    return PS1_CUTOUT_SERVICE + '?' + urlencode(params)


def cutouts_ps1(request):
    """Redirect to the Pan-STARRS cutout for the requested position.

    The lookup behind it is cached, as the browser asks for the image once per
    position on the page and again for every popup.
    """
    ra, dec, fov, size = [request.GET.get(_) for _ in ['ra', 'dec', 'fov', 'size']]

    try:
        ra, dec, fov = float(ra), float(dec), float(fov)
        size = int(size or CUTOUT_SIZE)
    except (TypeError, ValueError):
        raise Http404("Malformed position")

    cid = 'cutouts_ps1_%.6f_%.6f_%g_%d' % (ra, dec, fov, size)
    url = cache.get(cid)

    if url is None:
        try:
            url = ps1_url(ra, dec, fov, size)
        except Exception:
            url = None

        # Failures are cached too, and for less, so that a position outside the
        # survey does not query the archive again on every reload
        cache.set(cid, url or '', 3600 if url else 300)

    if not url:
        raise Http404("No Pan-STARRS images at this position")

    return redirect(url)


def resolve_position(string):
    """Resolve a name or a coordinate string, caching what came back.

    Names go to SIMBAD, TNS, Sesame and SIMBAD's mirrors in turn, so the same
    list of positions resubmitted - which is what changing the size or the
    survey selection does - should not repeat any of it.
    """
    cid = 'cutouts_resolve_' + hashlib.md5(string.encode('utf-8')).hexdigest()
    result = cache.get(cid)

    if result is None:
        try:
            target = cds.resolve(string)
        except Exception:
            target = None

        if target is not None:
            result = {
                'ra': target.ra.deg,
                'dec': target.dec.deg,
                'l': target.galactic.l.deg,
                'b': target.galactic.b.deg,
            }
        else:
            result = {}

        cache.set(cid, result, 24 * 3600 if result else 600)

    return result or None


def get_selected(request):
    """The surveys the form starts with - the ones this browser was last left
    on, and the default set if it has never been here."""
    stored = request.COOKIES.get(SELECTION_COOKIE)

    if stored is None:
        return [_ for _ in CUTOUT_SURVEYS if CUTOUT_SURVEYS[_].get('default')]

    # Whatever a survey was called when the cookie was written, only the ones
    # still offered are worth ticking
    return [_ for _ in stored.split('|') if _ in CUTOUT_SURVEYS]


def get_fov(request):
    """The size the form starts with, as the value and the units it is in -
    the ones this browser was last left on, or the default."""
    value, _, units = request.COOKIES.get(FOV_COOKIE, '').partition('|')

    try:
        value = float(value)
    except ValueError:
        value = FOV_DEFAULT

    return value, units if units in UNITS else FOV_UNITS_DEFAULT


def cutouts(request):
    """Bulk preview of multi-wavelength images of arbitrary sky positions."""
    fov_value, fov_units = get_fov(request)

    context = {
        'groups': get_survey_groups(),
        'fov_value': fov_value,
        'fov_units': fov_units,
        'selected': get_selected(request),
        'max_positions': MAX_POSITIONS,
    }

    # The form itself posts, so that a list of positions is not carried in the
    # URL. A position may still be passed in a link, though - which is how
    # anything elsewhere would point at this page
    if request.method == 'POST':
        data = request.POST
    elif request.GET.get('coords') or request.GET.get('multicoords'):
        data = request.GET
    else:
        return TemplateResponse(request, 'cutouts.html', context=context)

    context['coords'] = data.get('coords', '')
    context['multicoords'] = data.get('multicoords', '')

    # An unticked survey is simply absent from what the form posts, so an empty
    # selection is only taken at face value when it came from the form itself
    if request.method == 'POST' or 'surveys' in data:
        context['selected'] = [_ for _ in data.getlist('surveys') if _ in CUTOUT_SURVEYS]

    context['fov_units'] = data.get('fov_units', context['fov_units'])
    if context['fov_units'] not in UNITS:
        context['fov_units'] = FOV_UNITS_DEFAULT

    try:
        context['fov_value'] = float(data.get('fov_value'))
    except (TypeError, ValueError):
        pass

    fov = context['fov_value'] / UNITS[context['fov_units']]
    fov = min(max(fov, FOV_MIN), FOV_MAX)
    context['fov'] = fov

    # Single position and the multi-line list are just concatenated, so that
    # the one is a convenience and not a separate mode
    positions = [_.strip() for _ in
                 [context['coords']] + context['multicoords'].splitlines()
                 if _.strip()]

    if len(positions) > MAX_POSITIONS:
        context['truncated'] = len(positions)
        positions = positions[:MAX_POSITIONS]

    targets = []

    for position in positions:
        target = {'query': position}
        result = resolve_position(position)

        if result is None:
            target['message'] = "Cannot resolve the position: " + position
        else:
            target.update(result)
            target['cutouts'] = [_ for _ in
                                 [get_cutout(sid, result['ra'], result['dec'], fov)
                                  for sid in CUTOUT_SURVEYS if sid in context['selected']]
                                 if _ is not None]

        targets.append(target)

    context['targets'] = targets

    response = TemplateResponse(request, 'cutouts.html', context=context)

    # Only what was asked for in the form itself is worth remembering, so that
    # following someone else's link does not rewrite your own selection
    if request.method == 'POST':
        response.set_cookie(SELECTION_COOKIE, '|'.join(context['selected']),
                            max_age=COOKIE_AGE, samesite='Lax')
        response.set_cookie(FOV_COOKIE, '%g|%s' % (context['fov_value'], context['fov_units']),
                            max_age=COOKIE_AGE, samesite='Lax')

    return response
