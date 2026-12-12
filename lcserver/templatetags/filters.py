from django import template
from django.template.defaultfilters import stringfilter
from django.template.defaultfilters import stringfilter
from django.utils.html import escape
from django.utils.safestring import mark_safe

import datetime
import uuid
import humanize
import re
import fnmatch

import numpy as np

register = template.Library()


@register.filter
def header_to_string(header):
    return header.tostring('\n').strip()


@register.filter
def time_from_unix(unix):
    if unix:
        return datetime.datetime.utcfromtimestamp(int(unix))
    else:
        return None


@register.filter
def user(user):
    """
    Format User object in a readable way
    """
    result = ""

    if user.first_name or user.last_name:
        result = user.first_name + " " + user.last_name
    else:
        result = user.username

    return result


@register.filter
def timestamp(time):
    """
    Format user-readable timestamp
    """

    return time.strftime('%Y-%m-%d %H:%M:%S UTC')


@register.filter
def unix(time):
    """
    Return UNIX timestamp
    """

    return time.timestamp()


@register.filter
def make_uuid(x):
    return str(uuid.uuid1())


@register.filter
def naturalsize(size):
    return humanize.naturalsize(size, binary=True)


@register.filter
def to_sexadecimal(value, plus=False):
    avalue = np.abs(value)
    deg = int(np.floor(avalue))
    min = int(np.floor(60.0*(avalue - deg)))
    sec = 3600.0*(avalue - deg - 1.0*min/60)

    string = '%02d %02d %04.1f' % (deg, min, sec)

    if value < 0:
        string = '-' + string
    elif plus:
        string = '+' + string

    return string


@register.filter
def to_sexadecimal_plus(value):
    return to_sexadecimal(value, plus=True)


@register.filter
def to_sexadecimal_hours(value):
    return to_sexadecimal(value*1.0/15)


@register.filter
def grep(items, arg):
    """List items that do not match the regular expression are removed."""
    pattern = re.compile(arg)

    items_out = [item for item in items if pattern.search(str(item))]

    return items_out


@register.filter
def fnmatch_filter(items, pattern):
    """Filter list of items using glob-style wildcard pattern (*, ?)."""
    return [item for item in items if fnmatch.fnmatch(str(item), pattern)]


@register.filter
def sort(items):
    return sorted(items)


from astropy.table import Table

# Columns shown with five decimals: coordinates in degrees, and times as JD or
# MJD - whether named mjd, hjd, bjd_tdb, jd_2450000, btjd or just time
PRECISE_NAMES = re.compile(r'^((ra|dec?)(j2000|_?deg|_icrs)?'
                           r'|[bhr]?m?jd(_\w+)?|bt?jd|bkjd|time|epoch|date_?obs)$')

@register.filter
def show_table(table, maxrows=100):
    contents = ""

    # Ensure it is a Table
    table = Table(table)

    try:
        if maxrows and len(table) > maxrows:
            table = table[:maxrows]

        for col in table.itercols():
            if col.info.dtype.kind == 'f':
                name = re.sub(r'\W+', '_', col.name.lower()).strip('_')
                values = np.abs(np.asarray(col, dtype=float))
                values = values[np.isfinite(values)]
                largest = np.max(values) if len(values) else 0

                if PRECISE_NAMES.match(name):
                    col.info.format = '.5f'
                elif name in ['x', 'y']:
                    col.info.format = '.2f'
                elif 1e3 <= largest < 1e12:
                    # Neither 1.235e+04 nor four figures of it, but all its
                    # digits, and decimals while the number is short enough
                    if np.all(values == np.round(values)):
                        col.info.format = '.0f'
                    else:
                        col.info.format = f'.{max(1, 6 - int(np.log10(largest)))}f'
                else:
                    col.info.format = '.4g'
            elif col.name in ['flags']:
                col.info.format = '#x'

        contents = "\n".join(table.pformat_all(
            html=True,
            tableclass="table table-sm table-bordered text-center",
            tableid='table_targets',
        ))
    except:
        import traceback
        traceback.print_exc()
        pass

    return mark_safe(contents)


@register.filter
def header_to_string(header):
    """A FITS header as HTML: keywords, values and comments told apart by
    colour, and each card a line of its own that fits_header_filter.js may
    hide."""
    lines = []

    for card in header.cards:
        cstr = escape(str(card).rstrip())

        if m := re.match(r'^(HISTORY|COMMENT|END)\b(.*)$', cstr):
            lines.append(f"<span class='text-secondary'>{m[1]}</span>"
                         f"<span class='text-info'>{m[2]}</span>")
        elif m := re.match(r'^([^=]+)=(\s*(&#x27;.*?&#x27;|\S+)\s*)(/.*)?$', cstr):
            lines.append(f"<span class='text-primary'>{m[1]}</span>"
                         f"<span class='text-secondary'>=</span>"
                         f"<span class='text-body-emphasis'>{m[2]}</span>"
                         f"<span class='text-info'>{m[4] or ''}</span>")
        elif cstr:
            lines.append(cstr)

    # The line break inside each line's span, so that hiding a line hides it too
    contents = "".join(f"<span class='fits-header-line'>{line}"
                       f"{'' if i == len(lines) - 1 else chr(10)}</span>"
                       for i, line in enumerate(lines))

    return mark_safe(contents)


@register.filter('startswith')
def startswith(text, starts):
    if isinstance(text, str):
        return text.startswith(starts)
    return False
