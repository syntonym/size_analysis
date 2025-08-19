# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "click",
#     "imageio",
#     "lacss",
#     "numpy",
#     "bokeh",
#     "jax",
# ]
# ///

from fractions import Fraction
import math
import os.path
import subprocess
import warnings
import sys

import bokeh
from bokeh.plotting import figure
from bokeh.layouts import row, column
from bokeh.io import show
from bokeh.embed import json_item
from bokeh.models import Plot, CustomJSTransform, ColumnDataSource, CustomJS, CustomJSHover, HoverTool, TapTool, HoverTool, Button
from bokeh.palettes import viridis, gray

import click

import numpy as np

from skimage.measure import regionprops

import lacss.deploy
from lacss.deploy import model_urls
from lacss.deploy.predict import Predictor

import imageio.v3


class ClickFractionType(click.ParamType):

    name = "fraction"

    def convert(self, value, param, ctx):
        return Fraction(value)



warnings.filterwarnings("ignore", module="lacss")


class Model:

    def __init__(self, model_file, score_threshold=0.20, nms_iou=0.3, segmentation_threshold=0.5):
        self._model_file = model_file
        self._predictor = Predictor(model_file)
        self._score_threshold = score_threshold
        self._nms_iou = nms_iou
        self._segmentation_threshold = segmentation_threshold

    def label(self, image):
        HINT = 768/2
        predictions = self._predictor.predict(image, reshape_to=[round(HINT * 1024 / 768), HINT], score_threshold=self._score_threshold, nms_iou=self._nms_iou, segmentation_threshold=self._segmentation_threshold)
        return predictions
        #return label


def convert_to_grayscale(img):
    grayscale = img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114
    return grayscale


def find_labels(mask):
    labels = []
    for i in range(1, np.max(mask)+1):
        if np.sum(mask == i) > 0:
            labels.append(i)
    return np.array(labels)


def calculate_size(label, factor=5.188):
    sizes = []
    for i in range(1, np.max(label)+1):
        size = np.sum(label == i)
        sizes.append(size)
    return np.array(sizes)


def calculate_location(label):
    location_x = []
    location_y = []
    for i in range(1, np.max(label)+1):
        x, y = np.where(label == i)
        x = np.mean(x)
        y = np.mean(y)
        location_x.append(x)
        location_y.append(y)
    return location_x, location_y


def calculate_shown(size, threshold_size=800):
    stencil = (size >= threshold_size)
    return stencil


def calculate_selected(label, scores, eccentricity, size, labels, threshold_score=0.2, threshold_eccentricity=0.90, threshold_size=1300):
    indices = np.array(range(len(scores)))
    stencil = (scores>=threshold_score) & (eccentricity <= threshold_eccentricity) & (size >= threshold_size)

    for border in [label[0:2, :], label[-3:-1, :], label[:, 0:2], label[:, -3:-1]]:
        for label in find_labels(border):
            stencil[np.where(labels == label)[0]] = False
    return indices[stencil]


def color_by_value(mask, values):
    out = mask.copy()
    max = np.max(np.array(values)[~np.isnan(values)])
    for i, value in enumerate(values):
        if np.isnan(value):
            continue
        x =(value / max) * np.iinfo(out.dtype).max
        out[mask == i+1] = x
    return out


def rescale(img):
    img = img.copy()
    stencil = (img == 0)
    m = np.iinfo(img.dtype).max
    img = ((img / np.max(img)) * (m/2) + (m/2))
    img[stencil] == 0
    return img


def normalize_path(filename):
    _, name = os.path.split(filename)
    name, _ = name.rsplit(".", maxsplit=1)
    return name


def make_download(download_sources, name):
    DOWNLOAD_CODE = """
    function sources_to_csv(source) {
        const lines = ['Area [μm2],Diameter [μm],Eccentricity [0-1]']
        for (let i = 0; i<source.selected.indices.length; i++) {
            var idx = source.selected.indices[i];
            lines.push(source.data['area'][idx] + ',' + source.data['diameter'][idx] + ',' + source.data['eccentricity'][idx]);
        }
        return lines.join('\\n').concat('\\n');
    }
    const filename = download_name;
    const filetext = sources_to_csv(sources);
    const blob = new Blob([filetext], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement('a')
    link.href = URL.createObjectURL(blob)
    link.download = filename
    link.target = '_blank'
    link.style.visibility = 'hidden'
    link.dispatchEvent(new MouseEvent('click'))
    """

    button = Button(label="Download", button_type="success")
    button.js_on_click(CustomJS(args={'sources':download_sources, 'download_name': name} ,code=DOWNLOAD_CODE))
    return button




def make_figures(name, image, mask, intensity, scores, eccentricity, size, selected, axis_major_length, axis_minor_length, centroid, orientation, area, diameter):
    """
    Make the bokeh figure to show (left) the image (in grayscale) with dots indicating identified organoids and
    (right) an image with the actual mask

    Arguments:
        image [np.array N x M x 3, u8] - color image
        mask [np.array N x M, bool] - mask
        scores [np.array L, u8] - scores for each label
        eccentricity [np.array L, u8] - eccentricity for each label
        size [np.array L, u8] - size for each label
        selected [np.array L, u8] - for each label whether it was identified size for each label
    """

    assert len(image.shape) == 3
    assert image.shape[2] == 3
    assert len(mask.shape) == 2
    assert image.shape[0] == mask.shape[0]
    assert image.shape[1] == mask.shape[1]

    # prepare image data

    mask_image = rescale(mask)

    image_grayscale = intensity

    data_images = dict(image=[image_grayscale], mask_image=[mask_image])
    source_images = ColumnDataSource(data_images)


    # prepare label data

    # calculate radius for a circle of the same size as the label
    radius = np.sqrt(size / np.pi)

    assert centroid.shape[1] == 2
    x = centroid[:, 0]
    y = centroid[:, 1]

    data_label = {"radius": radius, "x": x, "y": y, "score": scores, "eccentricity": eccentricity, "size": size, "area": area, "diameter": diameter, "major": axis_major_length, "minor": axis_minor_length, "orientation": -orientation}
    source_label = ColumnDataSource(data_label)
    source_label.selected.indices = selected


    # Create Plots

    # calculate aspect ratio from image
    image_height, image_width, _ = image.shape
    FRAME_WIDTH = 600
    FRAME_HEIGHT = round((FRAME_WIDTH / image_width) * image_height)

    p1 = figure(frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT, tools="", x_range=(0, image_width), y_range=(0, image_height))
    tap_tool = TapTool(mode="xor")
    p1.add_tools(tap_tool)
    hover_tool = HoverTool(tooltips=[("Score", "@score"), ("Eccentricity", "@eccentricity"), ("Area [μm2]", "@area"), ("Diameter [μm]", "@diameter"), ("Size [pixel]", "@size")])
    p1.add_tools(hover_tool)

    p2 = figure(frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT, tools="", x_range=(0, image_width), y_range=(0, image_height))


    # Create renderers

    palette = gray(min(np.max(mask), 256))
    p1.image(source=source_images, image="image", x=0, y=0, dw=image_width, dh=image_height, palette=palette, level="image")
    p2.image(source=source_images, image="mask_image", x=0, y=0, dw=image_width, dh=image_height, palette=palette, level="image")

    r = p1.ellipse(source=source_label, x="y", y="x", height="major", width="minor", angle="orientation", color="blue", line_alpha=1, fill_alpha=0.2)
    r.nonselection_glyph = r.glyph.clone(line_color="red", fill_color="red")

    tap_tool.renderers = [r]
    hover_tool.renderers = [r]

    download_button = make_download(source_label, name + ".csv")

    return column(row(p1, p2), download_button)


def download_model_file(path, save_path):
    if not os.path.exists(save_path):
        print("Downloading model file")
        p = subprocess.run(["curl", "-L", path, "-o", save_path], check=True)

@click.command()
@click.argument("path")
@click.option("--segmentation-threshold", default=0.5, help="Threshold value for segmentation")
@click.option("--nms-iou", default=0.3, help="IOU threshold value for non-max-supression post-processing")
@click.option("--micron-per-pixel", default=Fraction(400, 188), type=ClickFractionType(), show_default=True, help="Conversion factor in microns per pixel")
@click.option("--download-model/--fail-without-model", default=True, help="Automatically download model, or abort without model file")
def cli(path, segmentation_threshold, nms_iou, micron_per_pixel, download_model):
    """Estimate the size of microtissues in TIF images

    \b
    Arguments:
     PATH - path to image of microtissue

    \b
    Outputs:
     size_analysis.html - HTML page to include/exclude identifies microtissues
                          and download data CSV

    size_analysis.py takes a TIF image as input, identifies microtissues with
    the deep-learning model LACSS, filters candidates by size and eccentricity,
    gives the user an interactive GUI to filter out false-positives, and
    generates a CSV with the size of each identifies microtissue.

    The script generates the output file `size_analysis.html` and automatically
    opens it in a browser. The HTML file shows on the left the input image and
    one ellipse for each identified microtissue. Blue ellipsis are included
    into the analysis, red ellipsis are excluded either due to low score, small
    size, or abnormal eccentricity. Clicking a blue ellispis excludes it and
    clicking a red ellipsis includes it. The right side shows the exact mask of
    each identified microtissue.

    After checking that all included microtissues (blue ellipsis) are correct,
    clicking the `download` button on the bottom downloads a CSV file with the
    area, diameter and eccentricity of each included microtissue. The area is
    is the area of the mask as shown on the right image, the diameter is the
    length of the major axis of the fitted ellipsis (ellipsis is fitted with
    skimage.measure.regionprops, which has the same normalized second central
    moment as the mask). Values are converted to micrometers by multiplying with
    the `micron-per-pixel` factor, which by default is 400/188 [microns/pixels]
    and can be customized by the user.
    """

    if download_model:
        download_model_file(lacss.deploy.model_urls["default"], "model_file")
    else:
        if not os.path.exists("model_file"):
            click.echo("Model file `model_file` does not exist, aborting", err=True)
            sys.exit(1)

    model = Model("model_file", score_threshold=0, nms_iou=nms_iou, segmentation_threshold=segmentation_threshold)

    img = imageio.v3.imread(path)
    img = np.flipud(img)

    prediction = model.label(img)
    label = prediction["pred_label"]
    scores = prediction["pred_scores"]

    indices = find_labels(label)

    scores = scores[np.array([i-1 for i in indices])]

    intensity = convert_to_grayscale(img)
    regions = regionprops(label, intensity_image=intensity)

    eccentricity = np.array([region.eccentricity for region in regions])
    orientation = np.array([region.orientation for region in regions])
    axis_major_length = np.array([region.axis_major_length for region in regions])
    axis_minor_length = np.array([region.axis_minor_length for region in regions])
    centroid = np.array([region.centroid for region in regions])
    size = np.array([region.num_pixels for region in regions])
    area = size * float(micron_per_pixel**2)
    diameter = axis_major_length * float(micron_per_pixel)

    shown = calculate_shown(size)
    indices = indices[shown]
    scores, eccentricity, orientation, axis_major_length, axis_minor_length, centroid, size, area, diameter = scores[shown], eccentricity[shown], orientation[shown], axis_major_length[shown], axis_minor_length[shown], centroid[shown], size[shown], area[shown], diameter[shown]

    selected = calculate_selected(label, scores, eccentricity, size, indices)

    filename = normalize_path(path)
    p = make_figures(filename, img, label, intensity, scores, eccentricity, size, selected, axis_major_length, axis_minor_length, centroid, orientation, area, diameter)

    show(p)


if __name__ == "__main__":
    cli()
