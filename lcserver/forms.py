from django import forms

from crispy_forms.helper import FormHelper
from crispy_forms.layout import Layout, Field, Row, Column, Submit
from crispy_forms.bootstrap import (InlineField, PrependedText, InlineRadios,
                                   InlineCheckboxes)

from . import surveys
from . import processing  # Import to trigger decorator registration


class MultipleChoiceFieldNoValidation(forms.MultipleChoiceField):
    """Multiple choice field that doesn't validate choices (for dynamic IDs)."""
    def validate(self, value):
        pass


class TargetsFilterForm(forms.Form):
    query = forms.CharField(max_length=100, required=False, label="Filter Targets")
    show_all = forms.BooleanField(initial=False, required=False, label="Show all")

    def __init__(self, *args, show_all=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_method = 'GET'
        self.helper.form_action = 'targets'
        self.helper.form_show_labels = False
        self.helper.layout = Layout(
            Row(
                Column(
                    InlineField(PrependedText('query', 'Filter:', placeholder='Search targets by names, titles or usernames')),
                    css_class="col-md"
                ),
                Column(
                    InlineField('show_all'),
                    css_class="col-md-auto mt-2"
                ) if show_all else None,
            )
        )


class TargetNewForm(forms.Form):
    form_type = forms.CharField(initial='new_target', widget=forms.HiddenInput())
    name = forms.CharField(max_length=150, required=True, label="Target name or coordinates")
    title = forms.CharField(max_length=150, required=False, label="Optional title or comment")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_action = 'targets'
        self.helper.field_template = 'crispy_field.html'
        self.helper.layout = Layout(
            'form_type',
            Row(
                Column('name', css_class="col-md-4"),
                Column('title', css_class="col-md-8"),
                css_class='align-items-end'
            ),
            Submit('submit', 'New target', css_class='btn-primary')
        )


class TargetsActionsForm(forms.Form):
    """Form for bulk operations on targets."""
    targets = MultipleChoiceFieldNoValidation(required=False, widget=forms.CheckboxSelectMultiple)
    referer = forms.CharField(widget=forms.HiddenInput())

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_tag = False
        self.helper.form_action = 'targets_actions'
        self.helper.layout = Layout()


# Sources that hit an external service and keep the reply under cache/, so a
# new one is offered the switch without having to be listed here. Combined and
# the uploads only read files already on disk, so they have nothing to refresh.
NOT_CACHED_SOURCES = {'combined', 'uploads'}

CACHED_SOURCES = {sid for sid, cfg in surveys.SURVEY_SOURCES.items()
                  if cfg.get('processing_function') and sid not in NOT_CACHED_SOURCES}


def refresh_cache_field():
    """The 'query the survey again' switch.

    Expiring the cache on age would be wrong here: a survey may be knowingly
    down, and yesterday's data beats an error. So refreshing is always an
    explicit request.
    """
    return forms.BooleanField(
        required=False,
        initial=False,
        label='Ignore cache',
        # As a tooltip rather than help text, to keep the source forms compact
        widget=forms.CheckboxInput(attrs={
            'title': 'Discard the cached reply from this survey and fetch it again',
        }),
    )


def create_survey_form(source_id, survey_config):
    """Factory function to create a Django form for a survey source."""

    # Special case for 'info' form which has extra fields
    if source_id == 'info':
        class TargetInfoForm(forms.Form):
            form_type = forms.CharField(initial='target_info', widget=forms.HiddenInput())
            name = forms.CharField(max_length=150, required=False, label="Target name or coordinates")
            title = forms.CharField(max_length=150, required=False, label="Optional title or comment")
            g_minus_r = forms.FloatField(required=False, label="(g - r) color")
            B_minus_V = forms.FloatField(required=False, label="(B - V) color")
            # What 'Run everything' acquires. All on is what it has always
            # done; turning one off leaves a whole class of sources out of the
            # run. Named for the kinds in surveys.py rather than built from
            # them - there are two of them, and there is no sense in which a
            # third would appear without this form wanting a say in where it
            # goes. The info step is not a kind but a step of its own, which
            # may be left out to run the sources again on the coordinates and
            # colours an earlier run of it resolved - when it is slow, or its
            # services are down.
            kind_info = forms.BooleanField(
                required=False, initial=True, label='Info',
                widget=forms.CheckboxInput(attrs={
                    'title': "Include the info step in 'Run everything' - unticked, "
                             "the sources run on what an earlier run of it resolved",
                }),
            )
            kind_photometry = forms.BooleanField(
                required=False, initial=True, label='Photometry',
                widget=forms.CheckboxInput(attrs={
                    'title': "Include the lightcurve sources in 'Run everything'",
                }),
            )
            kind_spectroscopy = forms.BooleanField(
                required=False, initial=True, label='Spectroscopy',
                widget=forms.CheckboxInput(attrs={
                    'title': "Include the spectral sources in 'Run everything'",
                }),
            )
            refresh_cache = refresh_cache_field()

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.helper = FormHelper()
                self.helper.form_tag = False
                self.helper.field_template = 'crispy_field.html'
                self.helper.layout = Layout(
                    'form_type',
                    # The name and the title are the only controls here with
                    # anything to say, so they keep a line to themselves
                    Row(
                        Column('name', css_class="col-md-4"),
                        Column('title', css_class="col-md-8"),
                        css_class='align-items-end g-2'
                    ),
                    # The rest share one, as the sources do
                    Row(
                        Column('g_minus_r', css_class="col-auto"),
                        Column('B_minus_V', css_class="col-auto"),
                        Column('kind_info', css_class="col-auto ms-3 mb-1"),
                        Column('kind_photometry', css_class="col-auto mb-1"),
                        Column('kind_spectroscopy', css_class="col-auto mb-1"),
                        Column('refresh_cache', css_class="col-auto ms-auto me-1 mb-1"),
                        css_class='align-items-end g-2'
                    ),
                )
        return TargetInfoForm

    # Build field dict starting with form_type
    fields = {
        'form_type': forms.CharField(
            initial=f'target_{source_id}',
            widget=forms.HiddenInput()
        )
    }

    # Add custom fields from registry
    layout_fields = ['form_type']
    for field_name, field_config in survey_config.get('form_fields', {}).items():
        if field_config['type'] == 'choice':
            if source_id == 'ztf':
                # Special case: ZTF uses RadioSelect widget
                fields[field_name] = forms.ChoiceField(
                    label=field_config['label'],
                    choices=field_config['choices'],
                    initial=field_config['initial'],
                    required=field_config['required'],
                    widget=forms.RadioSelect
                )
            else:
                fields[field_name] = forms.ChoiceField(
                    label=field_config['label'],
                    choices=field_config['choices'],
                    initial=field_config['initial'],
                    required=field_config['required']
                )
        elif field_config['type'] == 'multiple':
            # Any number of a fixed set, as checkboxes rather than a list box:
            # what is on and what is off is then readable without clicking, and
            # a source whose set is short - which is why it is a set and not a
            # free field - loses nothing to the room they take
            fields[field_name] = forms.MultipleChoiceField(
                label=field_config['label'],
                choices=field_config['choices'],
                initial=field_config['initial'],
                required=field_config['required'],
                widget=forms.CheckboxSelectMultiple
            )
        elif field_config['type'] == 'text':
            fields[field_name] = forms.CharField(
                label=field_config['label'],
                initial=field_config.get('initial'),
                required=field_config['required'],
                widget=forms.TextInput(attrs={
                    'placeholder': field_config.get('placeholder', ''),
                    'title': field_config.get('help', ''),
                })
            )
        elif field_config['type'] == 'float':
            fields[field_name] = forms.FloatField(
                label=field_config['label'],
                initial=field_config['initial'],
                required=field_config['required']
            )
        layout_fields.append(field_name)

    # Every source that talks to an external service gets the same switch
    if source_id in CACHED_SOURCES:
        fields['refresh_cache'] = refresh_cache_field()
        layout_fields.append('refresh_cache')

    # Create form class dynamically
    FormClass = type(
        f'Target{source_id.upper()}Form',
        (forms.Form,),
        fields
    )

    # Define __init__ to add crispy form helper
    def form_init(self, *args, **kwargs):
        super(FormClass, self).__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_tag = False
        self.helper.field_template = 'crispy_field.html'

        # One row of controls rather than one per line. Most sources have only
        # a couple of settings, and a line each made their sections several
        # times taller than the controls themselves needed.
        columns = []

        for name in layout_fields:
            if name == 'form_type':
                continue

            content = name

            # ZTF's colour model reads better as radios side by side
            if source_id == 'ztf' and name == 'ztf_color_model':
                content = InlineRadios(name, template='crispy_radioselect_inline.html')

            # And so do checkboxes, for the same reason: a column of them would
            # be taller than the whole of the rest of the row
            elif isinstance(self.fields[name], forms.MultipleChoiceField):
                content = InlineCheckboxes(name, template='crispy_radioselect_inline.html')

            # Text is given the room left over - a name or a title has no
            # length to speak of - while a number, a choice or a checkbox
            # takes only what it needs
            if isinstance(self.fields[name], forms.CharField):
                width = 'col-12 col-sm'
            elif name == 'refresh_cache':
                width = 'col-auto ms-auto me-1 mb-1'
            else:
                width = 'col-auto'

            columns.append(Column(content, css_class=width))

        # align-items-end lines the checkbox up with the inputs beside it
        # rather than with the top of their labels
        self.helper.layout = Layout(
            'form_type',
            Row(*columns, css_class='align-items-end g-2') if columns else Layout(),
        )

    FormClass.__init__ = form_init
    return FormClass


# Auto-generate forms for all survey sources
_survey_forms = {}
for source_id, config in surveys.SURVEY_SOURCES.items():
    # Skip sources without processing functions (lightcurve-only sources)
    if config.get('processing_function') is None:
        continue
    _survey_forms[source_id] = create_survey_form(source_id, config)

# Named references for backward compatibility
TargetInfoForm = _survey_forms['info']
TargetZTFForm = _survey_forms['ztf']
TargetASASForm = _survey_forms['asas']
TargetCSSForm = _survey_forms['css']
TargetKWSForm = _survey_forms['kws']
TargetPTFForm = _survey_forms['ptf']
TargetTESSForm = _survey_forms['tess']
TargetDASCHForm = _survey_forms['dasch']
TargetAPPLAUSEForm = _survey_forms['applause']
TargetMMT9Form = _survey_forms['mmt9']
TargetCombinedForm = _survey_forms['combined']


def get_survey_form(source_id):
    """Get form class for a survey source."""
    return _survey_forms.get(source_id)
