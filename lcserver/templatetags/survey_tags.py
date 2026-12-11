"""Template tags and filters for survey data sources."""

from django import template

from .. import surveys

register = template.Library()


@register.filter
def survey_condition_met(source_config, target):
    """Check if survey requirements are met for a target.
    
    Checks:
    - Coordinate requirements (target_ra/target_dec)
    - Name requirements (target_name)
    - Declination constraints (min/max)
    
    Usage in template:
        {% if source_config|survey_condition_met:target %}
    """
    config = target.config
    
    # Check coordinate requirement
    if source_config.get('requires_coordinates', True):
        if 'target_ra' not in config or 'target_dec' not in config:
            return False
    
    # Check name requirement (for sources like KWS that use names instead of coordinates)
    if not source_config.get('requires_coordinates', True):
        if 'target_name' not in config:
            return False
    
    # Check declination limits
    dec_min = source_config.get('declination_min')
    dec_max = source_config.get('declination_max')
    
    if dec_min is not None:
        target_dec = config.get('target_dec')
        if target_dec is None or target_dec < dec_min:
            return False
    
    if dec_max is not None:
        target_dec = config.get('target_dec')
        if target_dec is None or target_dec > dec_max:
            return False
    
    return True


@register.filter
def cutout_for(target, source_id):
    """The HiPS a source's cutout shows for this target, and what to call it.

    The source's own cutout_hips, unless the step chose one for this target in
    particular - a source covering several surveys, each with its own imaging,
    writes {source_id}_cutout_hips (and _cutout_name) into the config, and
    that is preferred. None where neither names one.

    Usage in template:
        {% with cutout=target|cutout_for:source_id %}
    """
    source_config = surveys.get_survey_source(source_id) or {}
    config = target.config or {}

    hips = config.get(f'{source_id}_cutout_hips') or source_config.get('cutout_hips')

    if not hips:
        return None

    return {
        'hips': hips,
        'name': (config.get(f'{source_id}_cutout_name')
                 if config.get(f'{source_id}_cutout_hips')
                 else source_config.get('cutout_name')),
    }


@register.filter
def get_form(forms_dict, source_id):
    """Get form for a survey source from forms dictionary.

    The survey_forms dict is keyed by source_id (e.g., 'ztf'),
    so we just need to look up the source_id directly.

    Usage in template:
        {% with form=survey_forms|get_form:source_id %}
    """
    return forms_dict.get(source_id)


@register.filter
def source_state(target, source_id):
    """How a source fared: 'running', 'done', 'empty', 'failed' or ''.

    The target's own state field can only describe one step at a time, so the
    per-source record is what a section shows about itself. 'empty' is not one
    of the recorded states but read off the files, so the states are worked out
    once per target and kept for the rest of the page - a section asks for its
    own, and there are a score of them.

    Usage in template:
        {{ target|source_state:source_id }}
    """
    if not hasattr(target, '_source_states'):
        target._source_states = surveys.get_source_states(target)

    return target._source_states.get(source_id, '')


@register.filter
def upload_entries(target):
    """What has been uploaded to a target, for the uploads panel."""
    from ..processing.uploads import read_manifest
    return read_manifest(target.path())


@register.simple_tag
def upload_choices():
    """The choices the uploads panel offers for each file."""
    from ..processing import uploads
    return {'type': uploads.UPLOAD_TYPES, 'flux': uploads.UPLOAD_FLUX_MODES,
            'wave_unit': uploads.UPLOAD_WAVE_UNITS,
            'max_mb': uploads.UPLOAD_MAX_BYTES // 2**20}


@register.inclusion_tag('target_nav.html')
def target_nav(target, active):
    """The tabs every page of a target starts with, `active` being this one's."""
    from ..views_spectrum import has_spectra
    return {'target': target, 'active': active, 'has_spectra': has_spectra(target.path())}
