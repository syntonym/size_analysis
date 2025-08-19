# size_analysis.py

A python script to estimate the size of microtissues in TIF images.

## Recommended Installation

Make sure [uv](https://docs.astral.sh/uv/#installation) is installed. Download `size_analysis.py` and run it with

```
uv run size_analysis.py ARGUMENTS
```

uv will automatically install the necessary dependencies.

## Usage

`size_analysis.py` takes a TIF image as input, identifies microtissues with
the deep-learning model LACSS[0], filters candidates by size and eccentricity,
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

### Arguments:

PATH
: path to image of microtissue

### Options:

--segmentation-threshold FLOAT
: Threshold value for segmentation

--nms-iou FLOAT
: IOU threshold value for non-max-supression post-processing

--micron-per-pixel FRACTION
: Conversion factor in microns per pixel [default: 100/47]

--download-model / --fail-without-model
:Automatically download model, or abort without model file

--help
: Show help message and exit.

### Outputs:

`size_analysis.html`
: HTML page to include/exclude identifies microtissues and download data CSV

`[IMAGENAME].csv`
: CSV file with area, diameter and eccentricity for each identified microtissue.

## Limitations

The used deep-learning model LACCS[0] was originally trained for cell segmentation, not micro tissue segmentation.
Testing on microtissue images showed successful identification of microtissues with the parameters in this script, but no quantitative study was performed.

The model sometimes splits a microtissue into multiple smaller segments. There is currently no way to merge these separate segments into one bigger segment.
The user could finetune the parameters `segmentation-threshold` and `nms-iou` on a case-by-case basis.

# References

[0]
: Shrestha, P., Kuang, N. & Yu, J. Efficient end-to-end learning for cell segmentation with machine generated weak annotations. Commun Biol 6, 232 (2023). https://doi.org/10.1038/s42003-023-04608-5

