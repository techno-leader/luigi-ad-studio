"""Exports for finishing outside Luigi (B3): the editable Premiere assembly (E1).

    luigi/export/mediainfo.py   what a media file holds (codec, size, rotation, rate, audio layout), from ffmpeg
    luigi/export/fcp7.py        a small FCP7 XML (xmeml 4) writer: clips, native scale and position, linked audio,
                                audio levels, markers, per machine root
    luigi/export/handoff.py     handoff.json, the package manifest, and `luigi package verify`
    luigi/export/adobe/         the Premiere bridge client, ExtendScript snippets and the edits Luigi makes through it
"""
