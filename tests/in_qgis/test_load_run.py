"""A finished run loaded into QGIS: one group, every layer styled by its
kind and carrying the run's provenance."""

import shutil
import tempfile
import unittest
from pathlib import Path

from tests.in_qgis.support import ABOUT, qgis_app, write_run

from qgis.core import (  # isort: skip
    QgsCategorizedSymbolRenderer,
    QgsPalettedRasterRenderer,
    QgsProject,
    QgsSingleBandPseudoColorRenderer,
)

from qgis_plugin.groundshift_qgis import engine, styles  # isort: skip
from qgis_plugin.groundshift_qgis.qgis_layers import load_run  # isort: skip

NAN = float("nan")


class TestLoadRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        qgis_app()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        folder = Path(self.tmp) / "coffee_ethiopia_prescribe_20261220-140309"
        write_run(
            folder,
            [
                ("suitability_baseline.tif", "suitability", "coffee suitability",
                 [[0.2, 0.8], [NAN, 0.5]]),
                # The wider range first: alone, the second layer would get 0.6.
                ("change_ssp245_2021-2040.tif", "change", "change, ssp245",
                 [[-0.71, 0.2], [NAN, 0.0]]),
                ("change_ssp585_2081-2100.tif", "change", "change, ssp585",
                 [[-0.4, 0.53], [NAN, 0.1]]),
                ("opportunity_ssp245_2021-2040.tif", "opportunity", "opportunity zone",
                 [[1, 0], [NAN, 0]]),
                ("loss_ssp245_2021-2040.tif", "loss", "loss zone", [[0, 1], [NAN, 0]]),
                ("anchors.gpkg", "anchors", "calibration anchors",
                 [("Sidama", 0.553, True, "", (37.9, 5.84, 39.14, 7.17)),
                  ("Huila", None, False, "outside region", (-76.5, 1.5, -74.5, 3.0))]),
            ],
        )  # fmt: skip
        self.run = engine.read_run(folder)
        self.project = QgsProject()
        self.group = load_run(self.run, self.project)
        self.layers = {node.layer().name(): node.layer() for node in self.group.findLayers()}

    def tearDown(self):
        self.layers = None
        self.project.clear()
        # QGIS pools its GeoPackage connections, so Windows may still hold the
        # file; a leftover temporary folder is harmless.
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_one_group_named_for_the_run_with_every_layer_in_order(self):
        self.assertEqual(
            self.group.name(), "Groundshift: coffee, ethiopia, prescribe (20261220-140309)"
        )
        self.assertEqual(
            [node.layer().name() for node in self.group.findLayers()],
            [
                "anchors",
                "opportunity_ssp245_2021-2040",
                "loss_ssp245_2021-2040",
                "change_ssp245_2021-2040",
                "change_ssp585_2081-2100",
                "suitability_baseline",
            ],
        )
        self.assertTrue(all(layer.isValid() for layer in self.layers.values()))

    def test_every_layer_carries_what_it_is_and_the_run_s_provenance(self):
        for layer in self.layers.values():
            meta = layer.metadata()
            self.assertEqual(meta.abstract(), engine.provenance_text(ABOUT))
        self.assertEqual(
            self.layers["change_ssp245_2021-2040"].metadata().title(), "change, ssp245"
        )

    def test_suitability_is_a_blue_ramp_from_zero_to_one(self):
        renderer = self.layers["suitability_baseline"].renderer()
        self.assertIsInstance(renderer, QgsSingleBandPseudoColorRenderer)
        items = renderer.shader().rasterShaderFunction().colorRampItemList()
        self.assertEqual((items[0].value, items[0].color.name()), (0.0, "#cce3fd"))
        self.assertEqual((items[-1].value, items[-1].color.name()), (1.0, "#0e3d7e"))

    def test_change_layers_share_one_scale_symmetric_about_zero(self):
        for name in ("change_ssp245_2021-2040", "change_ssp585_2081-2100"):
            items = self.layers[name].renderer().shader().rasterShaderFunction().colorRampItemList()
            self.assertEqual(
                [(round(i.value, 6), i.color.name()) for i in items],
                [(-0.8, styles.LOSS_RED), (0.0, styles.NEUTRAL_GREY), (0.8, styles.GAIN_BLUE)],
            )

    def test_zones_are_one_colour_with_faint_grey_for_not(self):
        renderer = self.layers["opportunity_ssp245_2021-2040"].renderer()
        self.assertIsInstance(renderer, QgsPalettedRasterRenderer)
        classes = {c.value: c for c in renderer.classes()}
        self.assertEqual(classes[1].color.name(), styles.GAIN_BLUE)
        self.assertEqual(classes[0].color.name(), styles.NEUTRAL_GREY)
        self.assertLess(classes[0].color.alpha(), 255)
        loss = {c.value: c for c in self.layers["loss_ssp245_2021-2040"].renderer().classes()}
        self.assertEqual(loss[1].color.name(), styles.LOSS_RED)

    def test_anchors_are_outlines_red_when_alerting_and_labelled(self):
        layer = self.layers["anchors"]
        renderer = layer.renderer()
        self.assertIsInstance(renderer, QgsCategorizedSymbolRenderer)
        self.assertEqual(renderer.classAttribute(), "alert")
        colors = {c.value(): c.symbol().symbolLayer(0).strokeColor().name()
                  for c in renderer.categories()}  # fmt: skip
        self.assertEqual(colors[True], styles.ANCHOR_ALERT_COLOR)
        self.assertEqual(colors[False], styles.ANCHOR_COLOR)
        self.assertTrue(layer.labelsEnabled())
        self.assertEqual(layer.labeling().settings().fieldName, styles.ANCHOR_LABEL_EXPRESSION)

    def test_anchor_labels_read_as_intended(self):
        from qgis.core import QgsExpression, QgsExpressionContext, QgsExpressionContextUtils

        layer = self.layers["anchors"]
        labels = []
        for feature in layer.getFeatures():
            context = QgsExpressionContext(
                QgsExpressionContextUtils.globalProjectLayerScopes(layer)
            )
            context.setFeature(feature)
            labels.append(QgsExpression(styles.ANCHOR_LABEL_EXPRESSION).evaluate(context))
        self.assertEqual(labels, ["Sidama: 0.55 (ALERT)", "Huila: outside region"])

    def test_zooms_to_the_region_s_grids_in_the_project_s_crs(self):
        from qgis.core import QgsCoordinateReferenceSystem

        from qgis_plugin.groundshift_qgis.qgis_layers import group_extent

        self.project.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
        extent = group_extent(self.group, self.project)
        # The region's grids (38-40 E, 6-8 N), not anchors in other countries such
        # as Huila in Colombia, which would zoom out to half the world.
        self.assertEqual(
            [round(v, 6) for v in (extent.xMinimum(), extent.yMinimum(),
                                   extent.xMaximum(), extent.yMaximum())],
            [38.0, 6.0, 40.0, 8.0],
        )  # fmt: skip
        self.project.setCrs(QgsCoordinateReferenceSystem("EPSG:3857"))
        self.assertGreater(group_extent(self.group, self.project).xMaximum(), 4_000_000)

    def test_the_group_goes_on_top_and_loading_twice_makes_two_groups(self):
        second = load_run(self.run, self.project)
        root = self.project.layerTreeRoot()
        self.assertIs(root.children()[0], second)
        self.assertEqual(len(root.children()), 2)


if __name__ == "__main__":
    unittest.main()
