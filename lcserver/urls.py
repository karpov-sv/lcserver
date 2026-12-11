"""
URL configuration for lcserver project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/4.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path, re_path, include, reverse_lazy
from django.conf import settings

from django.contrib.auth import views as auth_views

from . import views
from . import views_celery
from . import views_about
from . import views_cutouts
from . import views_lightcurve
from . import views_models
from . import views_passbands
from . import views_spectrum
from . import views_references
from . import views_uploads

urlpatterns = [
    path('', views.index, name='index'),

    # Cutouts - a standalone utility, not tied to the targets
    # Where the data comes from - built from the source registry
    path('about/', views_about.about, name='about'),

    path('cutouts/', views_cutouts.cutouts, name='cutouts'),
    path('cutouts/ps1', views_cutouts.cutouts_ps1, name='cutouts_ps1'),

    # The photometric conversions everything else here is built on
    path('passbands/', views_passbands.passbands, name='passbands'),
    path('passbands/data/', views_passbands.passbands_data, name='passbands_data'),

    # The model atmosphere grids the SED fits are drawn from
    path('models/', views_models.models, name='models'),
    path('models/data/', views_models.models_data, name='models_data'),
    path('models/spectra/', views_models.models_spectra, name='models_spectra'),
    path('models/coverage/', views_models.models_coverage, name='models_coverage'),

    # Targets
    path('targets/', views.targets, {'id':None}, name='targets'),
    path('targets/actions/', views.targets_actions, name='targets_actions'),
    path('targets/<int:id>', views.targets, name='targets'),
    path('targets/<int:id>/state', views.target_state, name='target_state'),

    path('targets/<int:id>/lightcurve/', views_lightcurve.target_lightcurve, name='target_lightcurve'),
    path('targets/<int:id>/lightcurve_data/', views_lightcurve.load_lightcurve_data, name='load_lightcurve_data'),
    path('targets/<int:id>/fit_period/', views_lightcurve.fit_period, name='fit_period'),
    path('targets/<int:id>/fit_period_change/', views_lightcurve.fit_period_change, name='fit_period_change'),
    path('targets/<int:id>/dynamic_periodogram/', views_lightcurve.dynamic_periodogram, name='dynamic_periodogram'),
    path('targets/<int:id>/variability/', views_lightcurve.variability, name='variability'),
    path('targets/<int:id>/colour_references/', views_lightcurve.colour_references, name='colour_references'),
    path('targets/<int:id>/spectrum/', views_spectrum.target_spectrum, name='target_spectrum'),
    path('targets/<int:id>/spectrum_data/', views_spectrum.load_spectrum_json, name='load_spectrum_json'),
    path('targets/<int:id>/fit_sed/', views_spectrum.fit_sed, name='fit_sed'),
    path('targets/<int:id>/sed_fits/', views_spectrum.sed_fits, name='sed_fits'),
    path('targets/<int:id>/delete_sed_fits/', views_spectrum.delete_sed_fits, name='delete_sed_fits'),
    path('targets/<int:id>/sed_points/', views_spectrum.sed_points, name='sed_points'),
    path('targets/<int:id>/edit_sed_points/', views_spectrum.edit_sed_points, name='edit_sed_points'),
    path('targets/<int:id>/references/', views_references.target_references, name='target_references'),
    path('targets/<int:id>/catalogues/', views_references.target_catalogues, name='target_catalogues'),
    path('targets/<int:id>/upload/', views_uploads.upload_data, name='upload_data'),
    path('targets/<int:id>/edit_uploads/', views_uploads.edit_uploads, name='edit_uploads'),
    path('targets/<int:id>/files/', views.target_files, {'path': ''}, name='target_files'),
    path('targets/<int:id>/files/<path:path>', views.target_files, name='target_files'),
    path('targets/<int:id>/delete/<path:path>', views.target_file_delete, name='target_file_delete'),
    path('targets/<int:id>/preview/<path:path>', views.target_preview, name='target_preview'),
    path('targets/<int:id>/view/<path:path>', views.target_download, {'attachment': False}, name='target_view'),
    path('targets/<int:id>/download/<path:path>', views.target_download, {'attachment': True}, name='target_download'),

    # Celery queue
    path('queue/', views_celery.view_queue, {'id': None}, name='queue'),
    path('queue/list/', views_celery.queue_list, name='queue_list'),
    path('queue/<slug:id>', views_celery.view_queue, name='queue'),
    path('queue/<slug:id>/state', views_celery.get_queue, name='queue_state'),

    # Auth
    path('login/', auth_views.LoginView.as_view(), name='login'),
    path('logout/', auth_views.LogoutView.as_view(), name='logout'),
    path('password/', auth_views.PasswordChangeView.as_view(success_url=reverse_lazy('password_change_done')), name='password'),
    path('password/done/', auth_views.PasswordChangeDoneView.as_view(), name='password_change_done'),
    path('profile/', views.profile, name='profile'),

    # Admin panel
    path('admin/', admin.site.urls),
]
