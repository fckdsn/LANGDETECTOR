"""Clipboard commands shared by editable and selectable Tk text areas."""
import tkinter as tk


def set_clipboard(widget, text):
    if text:
        widget.clipboard_clear()
        widget.clipboard_append(text)


def clipboard_action(widget, action, editable=True):
    try:
        selected = widget.tag_ranges('sel')
        if action == 'all':
            widget.tag_add('sel', '1.0', 'end-1c')
            widget.mark_set('insert', 'end-1c')
        elif action in ('copy', 'cut') and selected:
            set_clipboard(widget, widget.get('sel.first', 'sel.last'))
            if editable and action == 'cut':
                widget.delete('sel.first', 'sel.last')
        elif editable and action == 'paste':
            value = widget.clipboard_get()
            if value:
                widget.edit_separator()
                if selected:
                    widget.delete('sel.first', 'sel.last')
                widget.insert('insert', value.replace('\r\n', '\n').replace('\r', '\n'))
                widget.edit_separator()
                widget.see('insert')
        elif editable and action == 'undo':
            widget.edit_undo()
    except tk.TclError:
        widget.bell()
    return 'break'


def bind_clipboard(widget, editable=True):
    def act(action):
        return clipboard_action(widget, action, editable)

    # Windows keycodes stay the same with a Cyrillic keyboard layout.
    def control(event):
        key = event.keysym.lower()
        if widget.tk.call('tk', 'windowingsystem') == 'win32':
            key = {65: 'a', 67: 'c', 86: 'v', 88: 'x', 90: 'z', 45: 'insert'}.get(event.keycode, key)
        action = {'a': 'all', 'c': 'copy', 'x': 'cut', 'v': 'paste',
                  'insert': 'copy', 'z': 'undo'}.get(key)
        if action:
            return act(action)

    widget.bind('<Control-KeyPress>', control)
    widget.bind('<Shift-Insert>', lambda _: act('paste'))
    menu = tk.Menu(widget, tearoff=False)
    for action, name, key in [('cut', 'Wytnij', 'X'), ('copy', 'Kopiuj', 'C'),
                              ('paste', 'Wklej', 'V'), ('all', 'Zaznacz wszystko', 'A'),
                              ('undo', 'Cofnij', 'Z')]:
        if editable or action in ('copy', 'all'):
            menu.add_command(label=name, accelerator=f'Ctrl+{key}',
                             command=lambda a=action: act(a))

    def show(event):
        widget.focus_set()
        if not widget.tag_ranges('sel'):
            widget.mark_set('insert', f'@{event.x},{event.y}')
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    widget.bind('<Button-3>', show)
