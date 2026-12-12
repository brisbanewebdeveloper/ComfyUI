#!/usr/bin/env python
import os
import sys

from imageio_ffmpeg import get_ffmpeg_exe

arguments = sys.argv[1:]
# System FFmpeg supports NVENC. Retain the bundled FFmpeg for muxing and other formats.
uses_nvenc = any(option == "-c:v" and value == "h264_nvenc" for option, value in zip(arguments, arguments[1:]))
binary = "/usr/bin/ffmpeg" if uses_nvenc else get_ffmpeg_exe()
os.execv(binary, [binary, *arguments])
