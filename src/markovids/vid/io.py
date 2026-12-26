import os
import numpy as np
import subprocess
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import toml
import warnings
from tqdm.auto import tqdm
from typing import Optional


class MP4WriterPreview:
    def __init__(
        self,
        filepath,
        frame_size=(640, 480),
        fps=100,
        pixel_format="yuv420p",
        codec="h264",
        threads=6,
        slices=25,
        slicecrc=1,
        crf=23,
        cmap="turbo",
        font=cv2.FONT_HERSHEY_SIMPLEX,
        text_pos=(30, 30),
    ):
        ext = os.path.splitext(filepath)[1]
        if ext != ".mp4":
            raise RuntimeError("Must use mp4 container (extension must be mp4)")
        self.filepath = filepath
        self.fps = fps
        self.pixel_format = pixel_format
        self.codec = codec
        self.threads = threads
        self.slices = slices
        self.slicecrc = slicecrc
        
        # adjust frame size to be even width and height
        width, height = frame_size

        if np.mod(width, 2) != 0:
            width += 1
            pad_width = 1
        else:
            pad_width = 0
        
        if np.mod(height, 2) != 0:
            height += 1
            pad_height = 1
        else:
            pad_height = 0

        self.pad = (pad_width, pad_height)
        self.frame_size = (width, height)
        self.pipe = None
        self.crf = crf
        self.cmap = get_cv2_colormap(cmap)  # only used for intensity images
        self.text_pos = text_pos
        self.font = font

    def open(self):
        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "fatal",
            "-framerate",
            str(self.fps),
            "-f",
            "rawvideo",
            "-s",
            "{:d}x{:d}".format(*self.frame_size),
            "-pix_fmt",
            self.pixel_format,
            "-i",
            "-",
            "-an",
            "-vcodec",
            self.codec,
            "-threads",
            str(self.threads),
            "-slices",
            str(self.slices),
            "-slicecrc",
            str(self.slicecrc),
            "-crf",
            str(self.crf),
            "-r",
            str(self.fps),
            self.filepath,
        ]

        self.pipe = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.STDOUT)


    def write_frames(
        self,
        frames,
        frames_idx=None,
        progress_bar=True,
        vmin=0,
        vmax=100,
        mark_frames=[],
        marker_color=[0, 0, 255],
        marker_size=.1,
        inscribe_frame_number=True,
    ):  # may need to enforce endianness...
        if self.pipe is None:
            self.open()

        if frames_idx is None:
            frames_idx = range(len(frames))

        assert len(frames) == len(frames_idx)


        
        if (self.pad[0] > 0) or (self.pad[1] > 0):
            use_frames_shape = list(frames.shape)
            # t x h x w x nchannels
            use_frames_shape[1] += self.pad[1] # height pad
            use_frames_shape[2] += self.pad[0] # width pad
            use_frames = np.zeros(tuple(use_frames_shape), dtype=frames.dtype)
            for i in range(len(frames)):
                use_frames[i] = cv2.copyMakeBorder(frames[i], 0, self.pad[1], 0, self.pad[0], cv2.BORDER_REFLECT)
        else:
            use_frames = frames

        if use_frames.ndim == 3:
            write_frames = pseudocolor_frames(use_frames, vmin=vmin, vmax=vmax, cmap=self.cmap)
        elif use_frames.ndim == 4:
            write_frames = use_frames
        else:
            raise RuntimeError("Wrong number of dims in frame data")

        for _idx, _frame in tqdm(
            zip(frames_idx, write_frames), total=len(frames), disable=not progress_bar
        ):
            _tmp_frame = _frame.copy()
            if inscribe_frame_number:
                inscribe_text(_tmp_frame, str(_idx), font=self.font, text_pos=self.text_pos)
            if _idx in mark_frames:
                mark_frame(_tmp_frame, marker_color, marker_size) 
            _tmp_frame = cv2.cvtColor(_tmp_frame.astype("uint8"), cv2.COLOR_RGB2YUV_I420)
            self.pipe.stdin.write(_tmp_frame.tobytes())

    def close(self):
        if self.pipe is not None:
            try:
                self.pipe.stdin.close()
            finally:
                self.pipe.wait()


class AviWriter:
    def __init__(
        self,
        filepath,
        frame_size=(640, 480),
        dtype=np.dtype("<u2"),
        fps=100,
        pixel_format="gray16le",
        codec="ffv1",
        threads=6,
        slices=25,
        slicecrc=1,
        prepend_args=None
    ):
        ext = os.path.splitext(filepath)[1]
        if ext != ".avi":
            raise RuntimeError("Must use avi container (extension must be avi)")
        self.filepath = filepath
        self.fps = fps
        self.pixel_format = pixel_format
        self.codec = codec
        self.threads = threads
        self.slices = slices
        self.slicecrc = slicecrc
        self.frame_size = frame_size
        self.dtype = dtype
        self.pipe = None
        self.prepend_args = prepend_args

    def open(self):
        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "fatal",
            "-framerate",
            str(self.fps),
            "-f",
            "rawvideo",
            "-s",
            "{:d}x{:d}".format(*self.frame_size),
            "-pix_fmt",
            self.pixel_format,
            "-i",
            "-",
            "-an",
            "-vcodec",
            self.codec,
            "-threads",
            str(self.threads),
            "-slices",
            str(self.slices),
            "-slicecrc",
            str(self.slicecrc),
            "-r",
            str(self.fps),
            f"'{self.filepath}'",
        ]

        
        full_cmd = " ".join(command)
        if self.prepend_args is not None:
            full_cmd = f"{self.prepend_args} ; {full_cmd}"

        self.pipe = subprocess.Popen(full_cmd, shell=True, stdin=subprocess.PIPE, stderr=subprocess.STDOUT, executable='/bin/bash')

    def write_frames(self, frames, progress_bar=True):  # may need to enforce endianness...
        if self.pipe is None:
            self.open()
        for i in tqdm(range(len(frames)), disable=not progress_bar):
            self.pipe.stdin.write(frames[i].astype(self.dtype).tobytes())

    def close(self):
        self.pipe.stdin.close()
        self.pipe.wait()
        return None


def AutoReader(filepath, **kwargs):
    ext = os.path.splitext(filepath)[1]
    if ext == ".dat":
        reader = RawFileReader(filepath, **kwargs)
    elif ext == ".avi":
        reader = AviReader(filepath, **kwargs)
    return reader


class RawFileReader:
    def __init__(
        self,
        filepath,
        frame_size=None,
        dtype=None,
        intrinsic_matrix=None,
        distortion_coeffs=None,
    ):
        # attempt to retrieve metadata
        try:
            metadata = toml.load(os.path.join(os.path.dirname(filepath), "metadata.toml"))
            cam, ext = os.path.splitext(os.path.basename(filepath))
        except FileNotFoundError:
            metadata = {}

        if frame_size is None:
            frame_size = (metadata[cam]["Width"], metadata[cam]["Height"])

        if dtype is None:
            dtype = pixel_format_to_np_dtype(metadata[cam]["PixelFormat"])

        self.dtype = dtype
        self.filepath = filepath
        self.frame_size = frame_size
        self.npixels = np.prod(self.frame_size)
        self.distortion_coeffs = distortion_coeffs
        self.intrinsic_matrix = intrinsic_matrix
        self.file_object = None
        self.downsample = None
        self.get_file_info()

    def open(self):
        self.file_object = open(self.filepath, "rb")

    def get_frames(self, frame_range=None):
        if self.file_object is None:
            self.open()
        if frame_range is None or isinstance(frame_range, tuple):
            # Tuple endpoints are inclusive and clipped to the available frames.
            start, end = (0, self.nframes - 1) if frame_range is None else frame_range
            start = min(max(0, start), self.nframes)
            count = max(0, min(end, self.nframes - 1) - start + 1)
            seek_point = start * self.bytes_per_frame
            read_points = count * self.npixels
            dims = (count, self.frame_size[1], self.frame_size[0])
        elif isinstance(frame_range, (int, np.integer)):
            seek_point = frame_range * self.bytes_per_frame
            read_points = self.npixels
            dims = (self.frame_size[1], self.frame_size[0])
        elif isinstance(frame_range, range):
            _tmp = np.asarray(list(frame_range))
            _tmp = _tmp[_tmp < self.nframes]
            if frame_range.step == 1:
                seek_point = _tmp[0] * self.bytes_per_frame
                read_points = ((_tmp[-1] - _tmp[0]) + 1) * self.npixels
                dims = ((_tmp[-1] - _tmp[0]) + 1, self.frame_size[1], self.frame_size[0])
            else:
                # if spacing is non-contiguous process as list
                dat = self.get_frames(_tmp)
                return dat
        elif isinstance(frame_range, (list, np.ndarray)):
            frame_range = np.asarray(frame_range)
            nframes = len(frame_range)
            dat = np.zeros((nframes, self.frame_size[1], self.frame_size[0]), dtype=self.dtype)
            for i, _frame in enumerate(frame_range[frame_range < self.nframes]):
                dat[i] = self.get_frames(_frame)
            return dat
        else:
            raise RuntimeError("Did not understand frame range type")

        self.file_object.seek(int(seek_point))
        dat = np.fromfile(file=self.file_object, dtype=self.dtype, count=read_points).reshape(dims)

        return dat

    def close(self):
        self.file_object.close()

    def undistort_frames(self, frames, progress_bar=True):
        if (self.intrinsic_matrix is not None) and (self.distortion_coeffs is not None):
            for i, _frame in tqdm(
                enumerate(frames),
                total=len(frames),
                desc="Removing frame distortion",
                disable=not progress_bar,
            ):
                frames[i] = cv2.undistort(_frame, self.intrinsic_matrix, self.distortion_coeffs)
        else:
            warnings.warn("No intrinsic matrix or distortion matrix, skipping undistortion")

        return frames

    def get_file_info(self):
        self.total_bytes = os.stat(self.filepath).st_size
        self.bytes_per_frame = np.prod(self.frame_size) * self.dtype.itemsize
        self.nframes = int(os.stat(self.filepath).st_size / self.bytes_per_frame)
        self.dims = (self.nframes, self.frame_size[1], self.frame_size[0])


# class AviReader:
#     def __init__(
#         self,
#         filepath,
#         threads=16,
#         slices=24,
#         slicecrc=1,
#         intrinsic_matrix=None,
#         distortion_coeffs=None,
#         **kwargs,
#     ):
#         self.filepath = filepath
#         self.threads = threads
#         self.slices = slices
#         self.slicecrc = slicecrc
#         self.intrinsic_matrix = intrinsic_matrix
#         self.distortion_coeffs = distortion_coeffs
#         self.get_file_info()

#     def open(self):
#         pass

#     def close(self):
#         pass

#     def get_file_info(self):
#         command = [
#             "ffprobe",
#             "-v",
#             "fatal",
#             "-show_entries",
#             "stream=width,height,pix_fmt,r_frame_rate,bits_per_raw_sample,nb_frames",
#             "-of",
#             "default=noprint_wrappers=1:nokey=1",
#             self.filepath,
#             "-sexagesimal",
#         ]

#         ffmpeg = subprocess.Popen(command, stderr=subprocess.PIPE, stdout=subprocess.PIPE)
#         out, err = ffmpeg.communicate()

#         if err:
#             print(err)
#         out = out.decode().split("\n")
#         self.frame_size = (int(out[0]), int(out[1]))
#         self.pixel_format = out[2]
#         self.fps = float(out[3].split("/")[0]) / float(out[3].split("/")[1])
#         self.bit_depth = int(out[4])
#         self.nframes = int(out[5])

#         if self.bit_depth == 16:
#             self.dtype = np.dtype("<u2")
#         elif self.bit_depth == 8:
#             self.dtype = np.dtype("<u1")
#         else:
#             raise RuntimeError(f"Cannot work with bit depth {self.bit_depth}")

#     def undistort_frames(self, frames, progress_bar=True):
#         if (self.intrinsic_matrix is not None) and (self.distortion_coeffs is not None):
#             for i, _frame in tqdm(
#                 enumerate(frames),
#                 total=len(frames),
#                 desc="Removing frame distortion",
#                 disable=not progress_bar,
#             ):
#                 frames[i] = cv2.undistort(_frame, self.intrinsic_matrix, self.distortion_coeffs)
#         return frames

#     def get_frames(self, frame_range=None):
#         import datetime
#         list_order = None
#         if frame_range is None:
#             use_frames = np.arange(self.nframes).astype("int16")
#             frame_select = [
#                 "-ss",
#                 str(datetime.timedelta(seconds=use_frames[0] / self.fps)),
#                 "-vframes",
#                 str(len(use_frames)),
#             ]
#         elif isinstance(frame_range, range):
#             # ASSUMES THE RANGE IS CONTIGUOUS!!!!
#             # TODO: add a check
#             use_frame_range = np.asarray(list(frame_range))
#             use_frame_range = use_frame_range[use_frame_range<self.nframes]
#             frame_select = [
#                 "-ss",
#                 str(datetime.timedelta(seconds=use_frame_range[0] / self.fps)),
#                 "-vframes",
#                 str(len(use_frame_range)),
#             ]
#         elif isinstance(frame_range, (list, np.ndarray)):
#             # NEED TO REORDER USING THE LIST ORDER
#             use_frame_range = np.asarray(frame_range)
#             use_frame_range = use_frame_range[use_frame_range<self.nframes]
#             list_order = np.argsort(np.argsort(use_frame_range))
#             list_string = "+".join([f"eq(n\,{_frame})" for _frame in use_frame_range])
#             # list_string = 'eq(n\,1)'
#             frame_select = [
#                 "-vf",
#                 f"select={list_string}",
#                 "-vsync",
#                 "0",
#                 "-vframes",
#                 str(len(use_frame_range)),
#             ]
#         elif isinstance(frame_range, int):
#             frame_select = [
#                 "-ss",
#                 str(datetime.timedelta(seconds=frame_range / self.fps)),
#                 "-vframes",
#                 "1",
#             ]
#         else:
#             raise RuntimeError("Did not understand frame range")

#         command = (
#             ["ffmpeg", "-loglevel", "fatal", "-i", self.filepath]
#             + frame_select
#             + [
#                 "-f",
#                 "image2pipe",
#                 "-s",
#                 "{:d}x{:d}".format(*self.frame_size),
#                 "-pix_fmt",
#                 self.pixel_format,
#                 "-threads",
#                 str(self.threads),
#                 "-slices",
#                 str(self.slices),
#                 "-slicecrc",
#                 str(self.slicecrc),
#                 "-vcodec",
#                 "rawvideo",
#                 "-",
#             ]
#         )

#         pipe = subprocess.Popen(command, stderr=subprocess.PIPE, stdout=subprocess.PIPE)
#         out, err = pipe.communicate()
#         if err:
#             print("error", err)
#             return None

#         total_bytes = len(out)
#         bytes_per_frame = (self.bit_depth / 8) * np.prod(self.frame_size)
#         n_out_frames = int(total_bytes / bytes_per_frame)
#         dat = np.frombuffer(out, dtype=self.dtype).reshape(
#             (n_out_frames, self.frame_size[1], self.frame_size[0])
#         )
#         if list_order is not None:
#             dat = dat[list_order]
#         return dat


class AviReader:
    def __init__(
        self,
        filepath,
        threads=None,
        intrinsic_matrix=None,
        distortion_coeffs=None,
        prepend_args=None,
        **kwargs,
    ):
        self.filepath = filepath
        self.threads = threads
        self.intrinsic_matrix = intrinsic_matrix
        self.distortion_coeffs = distortion_coeffs
        self.prepend_args = prepend_args
        self.get_file_info()
        
    def open(self):
        pass

    def close(self):
        pass

    def get_file_info(self):
        command = [
            "ffprobe",
            "-v",
            "fatal",
            "-show_entries",
            "stream=width,height,pix_fmt,r_frame_rate,bits_per_raw_sample,nb_frames",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            f'"{self.filepath}"',
            "-sexagesimal",
        ]

        # activate = "source ~/conda_activate"
        ffprobe_cmd = " ".join(command)
        
        if self.prepend_args is None:
            full_cmd = ffprobe_cmd
        else:
            full_cmd = f"{self.prepend_args} ; {ffprobe_cmd}"

        ffmpeg = subprocess.Popen(full_cmd, shell=True, stderr=subprocess.PIPE, stdout=subprocess.PIPE, executable='/bin/bash')
        out, err = ffmpeg.communicate()
        if err:
            print(err)
        out = out.decode().split("\n")
        self.frame_size = (int(out[0]), int(out[1]))
        self.pixel_format = out[2]
        self.fps = float(out[3].split("/")[0]) / float(out[3].split("/")[1])
        self.bit_depth = int(out[4]) if out[4] != "N/A" else 8 # TODO we will just default to 8 for now
        self.nframes = int(out[5]) if out[5] != "N/A" else 200000 # TODO better handling

        if self.bit_depth == 16:
            self.dtype = np.dtype("<u2")
        elif self.bit_depth == 8:
            self.dtype = np.dtype("<u1")
        else:
            raise RuntimeError(f"Cannot work with bit depth {self.bit_depth}")

    def undistort_frames(self, frames, progress_bar=True):
        if (self.intrinsic_matrix is not None) and (self.distortion_coeffs is not None):
            for i, _frame in tqdm(
                enumerate(frames),
                total=len(frames),
                desc="Removing frame distortion",
                disable=not progress_bar,
            ):
                frames[i] = cv2.undistort(_frame, self.intrinsic_matrix, self.distortion_coeffs)
        else:
            warnings.warn("No intrinsic matrix or distortion coefficients, skipping undistortion")
        return frames

    def get_frames(self, frame_range=None, fast_seek=False):
        import datetime

        list_order = None
        input_opts = []
        output_opts = []
        if frame_range is None:
            use_frames = np.arange(self.nframes).astype("int16")
            output_opts = [
                "-ss",
                str(datetime.timedelta(seconds=use_frames[0] / self.fps)),
                "-vframes",
                str(len(use_frames)),
            ]
        elif isinstance(frame_range, range):
            use_frame_range = np.asarray(list(frame_range))
            use_frame_range = use_frame_range[use_frame_range < self.nframes]
            if frame_range.step == 1:
                input_opts = [
                    "-ss",
                    str(datetime.timedelta(seconds=use_frame_range[0] / self.fps)),
                ]
                output_opts = [
                    "-vframes",
                    str(len(use_frame_range)),
                ]
            else:
                dat = self.get_frames(use_frame_range)
                return dat
        elif isinstance(frame_range, (list, np.ndarray)):
            use_frame_range = np.asarray(frame_range)
            use_frame_range = use_frame_range[use_frame_range < self.nframes]
            # 1) process as range if frames are contiguous
            # 2) if spacing is large grab individual frames
            # 3) if spacing is small process using the vf select filter
            # 4) with fast seek turned on use more ram to read the file then return indexed results...
            if (np.diff(use_frame_range) == 1).all():
                dat = self.get_frames(range(use_frame_range[0], use_frame_range[-1] + 1))
                return dat
            elif fast_seek:
                dat = self.get_frames(range(min(use_frame_range), max(use_frame_range) + 1))
                idx = use_frame_range - min(use_frame_range)
                return dat[idx]
            elif np.abs(np.diff(use_frame_range)).mean() >= 10:
                dat = []
                for _frame in use_frame_range:
                    dat.append(self.get_frames(int(_frame)))
                return np.array(dat)
            else:
                list_order = np.argsort(np.argsort(use_frame_range))
                list_string = "+".join([f"eq(n\,{_frame})" for _frame in use_frame_range])
                output_opts = [
                    "-vf",
                    f"select={list_string}",
                    "-vsync",
                    "0",
                    "-vframes",
                    str(len(use_frame_range)),
                ]
        elif isinstance(frame_range, int):
            input_opts = [
                "-ss",
                str(datetime.timedelta(seconds=frame_range / self.fps)),
            ]
            output_opts = [
                "-vframes",
                "1",
            ]
        else:
            raise RuntimeError("Did not understand frame range")
        
        if self.threads is not None:
            input_opts1 = [
               "-threads",
                str(self.threads),
                "-i", 
                f'"{self.filepath}"', 
            ]
        else:
            input_opts1 = [
                "-i", 
                f'"{self.filepath}"', 
            ]

        command = (
            ["ffmpeg", "-loglevel", "fatal"]
            + input_opts
            + input_opts1
            + output_opts
            + [
                "-f",
                "image2pipe",
                "-s",
                "{:d}x{:d}".format(*self.frame_size),
                "-pix_fmt",
                self.pixel_format,
                #  "-threads",
                # str(self.threads),
                "-vcodec",
                "rawvideo",
                "-",
            ]
        )

        # activate = "source ~/conda_activate"
        ffprobe_cmd = " ".join(command)

        if self.prepend_args is None:
            full_cmd = ffprobe_cmd
        else:
            full_cmd = f"{self.prepend_args} ; {ffprobe_cmd}"
        # full_cmd = f"{activate} ; {ffprobe_cmd}"

        pipe = subprocess.Popen(full_cmd, stderr=subprocess.PIPE, shell=True, stdout=subprocess.PIPE, executable='/bin/bash')
        out, err = pipe.communicate()
        if err:
            print("error", err)
            return None

        total_bytes = len(out)
        nchannels = 1

        # TODO ADD little endian here, we don't support big-endian for now...
        if (self.pixel_format == "gray") or (self.pixel_format == "gray16le"):
            nchannels = 1
        elif (self.pixel_format == "bgr0") or (self.pixel_format == "rgb0"):
            nchannels = 4
        elif (self.pixel_format == "bgra") or (self.pixel_format == "rgba"):
            nchannels = 4
        elif (self.pixel_format == "bgr24") or (self.pixel_format == "rgb24"):
            nchannels = 3
        else:
            raise RuntimeError(f"Did not understand pixel format {self.pixel_format}")

        bytes_per_frame = (self.bit_depth / 8) * np.prod(self.frame_size) * nchannels
        n_out_frames = int(total_bytes / bytes_per_frame)

        dat = np.frombuffer(out, dtype=self.dtype).reshape(
            (n_out_frames, self.frame_size[1], self.frame_size[0], nchannels)
        )
        if nchannels == 1:
            dat = dat[..., 0]
        if isinstance(frame_range, int) and n_out_frames == 1:
            return dat[0]
        if list_order is not None:
            dat = dat[list_order]
        return dat


def downsample_frames(frames, downsample=4):
    # short circuit
    if downsample == 1:
        return frames
    nframes, height, width = frames.shape[:3]
    ds_frames = np.zeros((nframes, height // downsample, width // downsample), dtype=frames.dtype)
    for i in range(len(frames)):
        ds_frames[i] = cv2.resize(frames[i], ds_frames.shape[1:][::-1])
    return ds_frames


default_config = {"dtype": np.dtype("<u2"), "frame_size": (640, 480)}


def read_frames_multicam(
    paths: dict,
    frames: dict,
    config: dict = {},
    tick_period: float = 1e9,
    progress_bar: bool = True,
    downsample: Optional[int] = None,
):
    # config should contain frame_size and numpy data type
    # PATHs should be dictionary where camera is key...
    # CONFIGs should be dictionary where camera is key...
    # make sure we support inflating frames with nans...
    dat = {}
    for _path, _cam in paths.items():
        try:
            use_config = default_config | config[_cam]
        except KeyError:
            use_config = default_config
        ext = os.path.splitext(_path)[1]

        reader = AutoReader(_path, **use_config)
        _dat = reader.open()
        if type(reader).__name__ == "AviReader":
            _dat = reader.get_frames(frames[_cam], fast_seek=True).copy()
        else:
            _dat = reader.get_frames(frames[_cam]).copy()
        _dat = reader.undistort_frames(_dat, progress_bar=progress_bar)

        if downsample is not None:
            _dat = downsample_frames(_dat, downsample)

        dat[_cam] = _dat
        reader.close()

    return dat


def fill_timestamps(
    timestamps, use_timestamp_field="device_timestamp", capture_number="frame_id", period=0.01
):
    # TODO: add timestamp check as well, not just capture number
    capture_diff = timestamps[capture_number].diff()
    gaps = capture_diff > 1
    nmissing_frames = capture_diff[gaps] - 1

    new_timestamps = timestamps.copy()
    new_timestamps.index.name = "frame_index"
    # new_timestamps["is_pad"] = False
    new_timestamps = new_timestamps.reset_index().set_index(capture_number)[
        ["frame_index", use_timestamp_field]
    ]

    to_insert_index = []
    to_insert_values = []
    to_insert_array_loc = []
    
    for _index, _n_missing in nmissing_frames.items():
        new_idx = np.arange(-_n_missing, 0)
        cap_number = timestamps.loc[_index][capture_number]
        last_good_value = new_timestamps.loc[cap_number, use_timestamp_field]
        to_insert_index += (cap_number + new_idx).tolist()
        to_insert_values += (last_good_value + new_idx * period).tolist()
        to_insert_array_loc.append((new_timestamps.index.get_loc(cap_number) + 1, len(new_idx)))

    to_insert_values = {
        "frame_index": [np.nan] * len(to_insert_values),
        use_timestamp_field: to_insert_values,
    }
    insert_df = pd.DataFrame(to_insert_values, index=to_insert_index)
    insert_df.index.name = capture_number
    new_timestamps = pd.concat([new_timestamps, insert_df]).sort_index()
    new_timestamps.index = new_timestamps.index.astype("int")
    # new_timestamps.index = range(len(new_timestamps))  # should be contiguous anyhow...
    new_timestamps["frame_index"] = new_timestamps["frame_index"].astype("Int32")


    # TODO Drop last row if timestamp is NaN; is last frame is NaN, then
    # it passes previous checks and doesn't interpolate
    # 
    # May not be a common enough issue, but if last
    if pd.isna(new_timestamps[use_timestamp_field].iloc[-1]):
        new_timestamps = new_timestamps.iloc[:-1]

    return new_timestamps


def read_timestamps(path, tick_period=1e9, fill=False, fill_kwargs={}):
    import io

    with open(path, "r") as table:
        buffer = io.StringIO("\n".join(line.strip() for line in table))
        df = pd.read_table(buffer, delimiter="\t")
    df.index.name = "frame_index"
    try:
        df["frame_id"] = df["frame_id"].astype("int")
    except KeyError:
        df["frame_id"] = df["capture_number"].astype("int")
    df["system_timestamp"] /= tick_period
    df["device_timestamp"] /= tick_period
    df = df.sort_index()
    if fill:
        df = fill_timestamps(df, **fill_kwargs)
    return df


# TODO: add frame_id match here, at high rates the system timestamp
# will become unreliable...
# TODO: make fill false here, we're just adding and dropping nans anyway...
# def read_timestamps_multicam(
#     path: dict, use_timestamp_field: str = "system_timestamp", merge_tolerance=0.0035, fill=True
# ):
#     from functools import reduce

#     ts = {}
#     for _path, _cam in path.items():
#         # occassionally the filling logic will lead to weird
#         # discontinuities, so sort timestamps after this...
#         # alternatively, interpolate through other means...
#         ts[_cam] = read_timestamps(
#             _path,
#             fill=fill,
#             fill_kwargs={"use_timestamp_field": use_timestamp_field},
#         ).rename(columns={"frame_index": _cam}).sort_values(use_timestamp_field)

#     merged_ts = reduce(
#         lambda left, right: pd.merge_asof(
#             left,
#             right,
#             tolerance=merge_tolerance,
#             on=use_timestamp_field,
#             direction="nearest",
#         ),
#         ts.values(),
#     )
#     merged_ts.index = list(ts.values())[0].index

#     return ts, merged_ts


# TODO: flag for pushing fluorescence to next reflectance if needed...
def read_timestamps_multicam(
    path: dict,
    use_timestamp_field: str = "device_timestamp_ref",
    capture_number: str = "frame_id",
    merge_tolerance: float = 0.002,
    fill: bool = False,
    multiplexed: bool = True,
    return_equal_frames: bool = True,
    burn_in: int = 300,
    reference_camera: str = None,
    return_full_sync_only: bool = True,
    is_fluorescence_even: bool = True,
    is_fluo_first: bool = False,
):
    from functools import reduce
    import pandas as pd

    # old strategy used system timestamps
    # new strategy uses device timestamps after adjusting
    # to a reference frame_id
    #
    # we assume that frame_id is exposure number with hw triggering
    # thus frame_id = 200, e.g., should have the same timestamp across
    # cameras
    #
    # we subtract of t(frame_id=200) from device_timestamps, then merge
    ts = {}
    cameras = list(path.values())

    # reference camera is the first by default
    if reference_camera is None:
        reference_camera = cameras[0]
    for _path, _cam in path.items():
        ts[_cam] = read_timestamps(
            _path,
            fill=fill,
            fill_kwargs={"use_timestamp_field": use_timestamp_field},
        ).reset_index()
        ts[_cam]["frame_id"] = ts[_cam]["frame_id"].astype("Int32")
        ts[_cam]["frame_index"] = ts[_cam]["frame_index"].astype("Int32")

    if len(cameras) == 1:
        use_cam = cameras[0]
        ts = ts[use_cam]
        ts["device_timestamp_ref"] = ts["device_timestamp"] - ts["device_timestamp"].iat[0]
        cols = ts.columns
        # only rename columns that are not use_timestamp_field
        cols = pd.MultiIndex.from_tuples([(use_cam, _col) for _col in cols])
        cols = [_col if _col[1] != use_timestamp_field else _col[1] for _col in cols]
        ts.columns = cols
        return ts
    
    # find a common frame id after burn_in frames
    # here, we assume the first 100-200 frames may have
    # initialization issues typical with machine vision cams
    sets = [set(ts[_cam]["frame_id"][ts[_cam]["frame_id"] >= burn_in]) for _cam in cameras]
    common_ids = set.intersection(*sets)
    reference_frame_id = int(min(common_ids))

    # use the common id to get a device reference point for each camera...
    for _cam in cameras:
        idx = ts[_cam]["frame_id"] == reference_frame_id
        val = ts[_cam].loc[idx]["device_timestamp"].iat[0]
        ts[_cam]["device_timestamp_ref"] = ts[_cam]["device_timestamp"] - val

    for _cam in cameras:
        # normalize device timestamps after burn_in
        cols = ts[_cam].columns
        # only rename columns that are not use_timestamp_field
        cols = pd.MultiIndex.from_tuples([(_cam, _col) for _col in cols])
        cols = [_col if _col[1] != use_timestamp_field else _col[1] for _col in cols]
        ts[_cam].columns = cols

    if not multiplexed:
        merged_ts = reduce(
            lambda left, right: pd.merge_asof(
                left,
                right,
                tolerance=merge_tolerance,
                on=use_timestamp_field,
                direction="nearest",
            ),
            ts.values(),
        )
        merged_ts.index = list(ts.values())[0].index
        if return_full_sync_only:
            print(f"Dropping from timestamps: {merged_ts.isnull().any(axis=1).sum()} (frames)")
            print(f"Dropping from timestamps: {merged_ts.isnull().any(axis=1).mean() * 1e2:.3f} (%)")
            print(f"Average FPS: {1 / merged_ts[use_timestamp_field].diff().mean():.3f}")
            merged_ts = merged_ts.dropna()
        return ts, merged_ts
    else:
        # fluo is EVEN, reflect is ODD
        # note that with original slow parameters
        # it didn't matter of fluo was associated
        # with prev or next frame, with faster FPS
        # fluo must go with PREVIOUS reflectance
        fluo_ts = {}
        reflect_ts = {}
        for k, v in ts.items():
            # display(v)
            if is_fluorescence_even:
                fluo_ts[k] = v.loc[np.mod(v[k, "frame_id"], 2) == 0]
                reflect_ts[k] = v.loc[np.mod(v[k, "frame_id"], 2) == 1]
            else:
                fluo_ts[k] = v.loc[np.mod(v[k, "frame_id"], 2) == 1]
                reflect_ts[k] = v.loc[np.mod(v[k, "frame_id"], 2) == 0]
        merged_fluo_ts = reduce(
            lambda left, right: pd.merge_asof(
                left, right, tolerance=merge_tolerance, on=use_timestamp_field, direction="nearest"
            ),
            fluo_ts.values(),
        )
        merged_fluo_ts.index = merged_fluo_ts[(reference_camera, "frame_id")].to_numpy()
        merged_reflect_ts = reduce(
            lambda left, right: pd.merge_asof(
                left, right, tolerance=merge_tolerance, on=use_timestamp_field, direction="nearest"
            ),
            reflect_ts.values(),
        )
        merged_reflect_ts.index = merged_reflect_ts[(reference_camera, "frame_id")].to_numpy()
        if return_full_sync_only:

            #
            print(f"Dropping from fluorescence: {merged_fluo_ts.isnull().any(axis=1).sum()} (frames)")
            print(f"Dropping from reflectance: {merged_fluo_ts.isnull().any(axis=1).sum()} (frames)")
            print(f"Dropping from fluorescence: {merged_fluo_ts.isnull().any(axis=1).mean() * 1e2:.3f} (%)")
            print(f"Dropping from reflectance: {merged_fluo_ts.isnull().any(axis=1).mean() * 1e2:.3f} (%)")
            
            merged_fluo_ts = merged_fluo_ts.dropna()
            merged_reflect_ts = merged_reflect_ts.dropna()
        if return_equal_frames:
            # remember, we want the reflectance frames that came BEFORE fluorescence
            # especially with faster timestamps this can make a big diff in timing
            if is_fluo_first:
                adjustment = + 1
            else:
                adjustment = - 1
                
            adjusted_idx = merged_fluo_ts.index + adjustment
            common_idx = merged_reflect_ts.index.intersection(adjusted_idx)
            merged_reflect_ts = merged_reflect_ts.loc[common_idx]
            merged_fluo_ts = merged_fluo_ts.loc[common_idx - adjustment]

            error_reflect_to_fluo = (
                merged_fluo_ts[use_timestamp_field].values - merged_reflect_ts[use_timestamp_field].values
            )
            error_fluo_to_reflect = (
                merged_reflect_ts[use_timestamp_field].values[1:] - merged_fluo_ts[use_timestamp_field].values[:-1]
            )

            print(f"Average gap from exposure start reflect to fluo: {error_reflect_to_fluo.mean():.4f} (secs)")
            print(f"Average gap from exposure start fluo to reflect: {error_fluo_to_reflect.mean():.4f} (secs)")
            print(f"Average FPS for fluorescence: {1 / merged_fluo_ts[use_timestamp_field].diff().mean():.3f}")
            print(f"Average FPS for reflectance: {1 / merged_reflect_ts[use_timestamp_field].diff().mean():.3f}")

            # print number of dropped frames?

            # merged_fluo_ts = merge
        return fluo_ts, reflect_ts, merged_fluo_ts, merged_reflect_ts


def inscribe_text(frame, text, font=cv2.FONT_HERSHEY_SIMPLEX, text_pos=(30, 30)):
    cv2.putText(
        frame,
        text,
        text_pos,
        font,
        1,
        (255,255,255),
        2,
        cv2.LINE_AA,
    )


def pseudocolor_frames(
    stack: np.ndarray, cmap: int = cv2.COLORMAP_TURBO, vmin: float | None = None, vmax: float | None = None
) -> np.ndarray:
    """
    Apply an OpenCV colormap to a stack of images with explicit vmin/vmax scaling.

    Parameters
    ----------
    stack : np.ndarray
        Grayscale image(s), shape (H, W) or (N, H, W).
        dtype can be uint8/uint16/float.
    cmap : int
        OpenCV colormap constant (e.g., cv2.COLORMAP_VIRIDIS).
    vmin, vmax : float or None
        Intensity range to map to [0, 255].
        If None, defaults to stack.min() / stack.max().

    Returns
    -------
    np.ndarray
        Colored images, shape (H, W, 3) or (N, H, W, 3), dtype=uint8 (BGR).
    """
    single_image = stack.ndim == 2
    if single_image:
        stack = stack[None, ...]  # add frame axis

    if not isinstance(cmap, int):
        use_cmap = get_cv2_colormap(cmap)
    else:
        use_cmap = cmap

    stack = np.asarray(stack)

    # Pick scaling range
    if vmin is None:
        vmin = float(stack.min())
    if vmax is None:
        vmax = float(stack.max())

    # Normalize to [0, 255]
    norm = (stack.astype(np.float32) - vmin) / (vmax - vmin + 1e-12)
    norm = np.clip(norm, 0, 1)
    norm = (norm * 255).astype(np.uint8)

    # Apply colormap frame by frame
    colored = [cv2.applyColorMap(frame, use_cmap) for frame in norm]
    return colored[0] if single_image else np.stack(colored, axis=0)[..., ::-1]


# def pseudocolor_frames(frames, vmin=0, vmax=100, cmap=plt.get_cmap("turbo")):
#     nframes, height, width = frames.shape
#     pseudo_ims = np.zeros(
#         (nframes, height, width, 3), dtype="uint8"
#     )
#     for i, _img in enumerate(frames):
#         disp_img = _img.copy().astype("float32")
#         disp_img = (disp_img - vmin) / (vmax - vmin)
#         disp_img[disp_img < 0] = 0
#         disp_img[disp_img > 1] = 1
#         disp_img = np.delete(cmap(disp_img), 3, 2) * 255
#         pseudo_ims[i] = disp_img
#     return pseudo_ims


def mark_frame(frame, marker_color, marker_size):
    # bottom right for now
    height, width, channels = frame.shape
    x1, y1 = width, height
    x2, y2 = int(x1 - width * marker_size), int(y1 - height * marker_size)

    cv2.rectangle(
        frame,
        (x2, y2),
        (x1, y1),
        marker_color,
        -1
    )


def inscribe_masks(frames, masks, colors={1: [255,0,0], 2: [0,0,255]}, alpha=.5):
    color_mask = np.zeros_like(frames)
    for _idx, _color in colors.items():
        mask_idx = (masks == _idx)
        color_mask[mask_idx, :] = _color
    use_frames = frames * (1 - alpha) + alpha * color_mask
    return use_frames.astype("uint8")


def get_bground(
    dat_path,
    spacing=500,
    frame_size=(640, 480),
    dtype=np.dtype("<u2"),
    agg_func=np.nanmean,
    valid_range=(1000, 2000),
    median_kernels=(3, 5),
    interpolate_invalid=True,
    use_frames=None,
    **kwargs,
):
    from scipy import interpolate

    ext = os.path.splitext(dat_path)[1]
    reader = AutoReader(dat_path, frame_size=frame_size, dtype=dtype, **kwargs)
    reader.open()
    if use_frames is None:
        use_frames = range(0, reader.nframes, spacing)
    bground_frames = reader.get_frames(use_frames).astype("float32")
    bground_frames = reader.undistort_frames(bground_frames)
    reader.close()

    if valid_range is not None:
        if valid_range[0] is not None:
            bground_frames[bground_frames < valid_range[0]] = np.nan
        if valid_range[1] is not None:
            bground_frames[bground_frames > valid_range[1]] = np.nan
    bground = agg_func(bground_frames, axis=0)

    if valid_range is not None and interpolate_invalid:
        height, width = bground.shape
        xx, yy = np.meshgrid(np.arange(width), np.arange(height))
        zz = bground
        valid_pxs = ~np.isnan(zz.ravel())
        newz = interpolate.griddata(
            (xx.ravel()[valid_pxs], yy.ravel()[valid_pxs]),
            zz.ravel()[valid_pxs],
            (xx, yy),
            method="nearest",
            fill_value=np.nan,
        )

        bground = newz
        bground = bground.astype("float32") # recast
    # # interpolate nans and filter
    for _med in median_kernels:
        bground = cv2.medianBlur(bground, _med)

    return bground


def pixel_format_to_np_dtype(pixel_format: str):
    if pixel_format == "Coord3D_C16":
        np_dtype = np.dtype("<u2")
    elif pixel_format == "Mono8":
        np_dtype = np.dtype("<u1")
    else:
        raise RuntimeError("Did not understand pixel format!")

    return np_dtype


def format_intrinsics(intrinsics):
    intrinsic_matrix = {}
    distortion_coeffs = {}
    for k, v in intrinsics.items():
        intrinsic_matrix[k] = np.array(
            [
                [v["CalibFocalLengthX"], 0, v["CalibOpticalCenterX"]],
                [0, v["CalibFocalLengthY"], v["CalibOpticalCenterY"]],
                [0, 0, 1],
            ]
        )
        distortion_coeffs[k] = np.array([v["k1"], v["k2"], v["p1"], v["p2"], v["k3"]])
    return intrinsic_matrix, distortion_coeffs


def get_cv2_colormap(colormap_name) -> int:
    """
    Get OpenCV colormap constant from string name or pass through integer.
    
    Parameters
    ----------
    colormap_name : str or int
        Name of colormap (case-insensitive) or existing cv2 colormap constant.
        Supported names: "jet", "turbo", "viridis", "plasma", "inferno", "magma",
        "hot", "hsv", "cool", "spring", "summer", "autumn", "winter",
        "bone", "copper", "flag", "prism", "ocean", "rainbow", "parula"
    
    Returns
    -------
    int
        OpenCV colormap constant
        
    Raises
    ------
    ValueError
        If colormap name is not recognized
    """
    if isinstance(colormap_name, int):
        return colormap_name
        
    colormap_name = colormap_name.upper()
    
    colormap_mapping = {
        "JET": cv2.COLORMAP_JET,
        "TURBO": cv2.COLORMAP_TURBO,
        "VIRIDIS": cv2.COLORMAP_VIRIDIS,
        "PLASMA": cv2.COLORMAP_PLASMA,
        "INFERNO": cv2.COLORMAP_INFERNO,
        "MAGMA": cv2.COLORMAP_MAGMA,
        "HOT": cv2.COLORMAP_HOT,
        "HSV": cv2.COLORMAP_HSV,
        "COOL": cv2.COLORMAP_COOL,
        "SPRING": cv2.COLORMAP_SPRING,
        "SUMMER": cv2.COLORMAP_SUMMER,
        "AUTUMN": cv2.COLORMAP_AUTUMN,
        "WINTER": cv2.COLORMAP_WINTER,
        "BONE": cv2.COLORMAP_BONE,
        # "COPPER": cv2.COLORMAP_COPPER,
        # "FLAG": cv2.COLORMAP_FLAG,
        # "PRISM": cv2.COLORMAP_PRISM,
        # "OCEAN": cv2.COLORMAP_OCEAN,
        "RAINBOW": cv2.COLORMAP_RAINBOW,
        "PARULA": cv2.COLORMAP_PARULA,
    }
    
    if colormap_name not in colormap_mapping:
        available_maps = ", ".join(sorted(colormap_mapping.keys()))
        raise ValueError(f"Unknown colormap '{colormap_name}'. Available: {available_maps}")
    
    return colormap_mapping[colormap_name]
