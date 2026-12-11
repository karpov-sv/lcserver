"""Uploading data sets to a target, and saying what they are.

The files and their manifest are handled here; reading them is the uploads
step's, which every change here starts again, so that what the viewers show
always follows what is uploaded.
"""

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import HttpResponse, HttpResponseRedirect
from django.shortcuts import get_object_or_404
from django.urls import reverse
from django.views.decorators.http import require_POST

from . import models
from .processing import uploads
from .views import start_step


def _back(target):
    return HttpResponseRedirect(reverse('targets', kwargs={'id': target.id}) + '#section-uploads')


def _editable(request, target):
    """Whether the request may change the uploads, saying why not if not."""
    if not target.can_edit(request.user):
        messages.error(request, "You don't have permission to modify this target")
        return False

    if target.celery_id is not None:
        messages.warning(request, f"Target {target.id} is running - try again once it has finished")
        return False

    return True


@login_required
@require_POST
def upload_data(request, id):
    """Store the files given, and read them."""
    target = get_object_or_404(models.Target, id=id)

    if not target.can_edit(request.user):
        return HttpResponse("You don't have permission to modify this target", status=403)

    if not _editable(request, target):
        return _back(target)

    files = request.FILES.getlist('files')
    if not files:
        messages.warning(request, 'No file was chosen')
        return _back(target)

    stored = []
    for upload in files:
        if upload.size > uploads.UPLOAD_MAX_BYTES:
            messages.error(request, f'{upload.name} is {upload.size / 2**20:.1f} MB, over the '
                                    f'{uploads.UPLOAD_MAX_BYTES // 2**20} MB a file may be')
            continue

        stored.append(uploads.add_upload(target.path(), upload.name, upload.chunks())['name'])

    if stored:
        start_step(target, 'uploads')
        messages.success(request, f"Uploaded {', '.join(stored)}, and started reading")

    return _back(target)


@login_required
@require_POST
def edit_uploads(request, id):
    """Change what is said of the uploads, or delete one, and read them again."""
    target = get_object_or_404(models.Target, id=id)

    if not target.can_edit(request.user):
        return HttpResponse("You don't have permission to modify this target", status=403)

    if not _editable(request, target):
        return _back(target)

    basepath = target.path()

    delete = request.POST.get('delete', '')
    if delete.isdigit():
        uploads.remove_upload(basepath, int(delete))
        messages.success(request, 'Deleted the upload')
    else:
        entries = uploads.read_manifest(basepath)

        for entry in entries:
            key = str(entry['id'])

            if f'label_{key}' not in request.POST:
                continue

            entry['label'] = request.POST.get(f'label_{key}', '').strip() or entry['name']
            entry['band'] = request.POST.get(f'band_{key}', '').strip()
            entry['enabled'] = bool(request.POST.get(f'enabled_{key}'))

            for field, choices in (('type', uploads.UPLOAD_TYPES),
                                   ('flux', uploads.UPLOAD_FLUX_MODES),
                                   ('wave_unit', uploads.UPLOAD_WAVE_UNITS)):
                value = request.POST.get(f'{field}_{key}')
                if value in choices:
                    entry[field] = value

        uploads.write_manifest(basepath, entries)

    start_step(target, 'uploads')

    return _back(target)
