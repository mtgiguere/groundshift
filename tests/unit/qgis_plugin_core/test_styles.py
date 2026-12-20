"""How each kind of layer is drawn. Colours are the dataviz reference palette,
checked with its validator: one-hue blue for magnitude; red to grey to blue
for change (loss red, gain blue, grey for none), and zones in the same red
and blue, so loss and gain read the same everywhere."""

import pytest

from qgis_plugin.groundshift_qgis import styles


class TestSuitability:
    def test_one_hue_from_light_at_zero_to_dark_at_one(self):
        style = styles.raster_style("suitability")
        assert style.interpolated
        assert [s.value for s in style.stops][0] == 0.0
        assert [s.value for s in style.stops][-1] == 1.0
        assert style.stops[0].color == "#cce3fd"
        assert style.stops[-1].color == "#0e3d7e"


class TestChange:
    def test_red_for_loss_grey_for_none_blue_for_gain(self):
        style = styles.raster_style("change", extent=0.6)
        assert [(s.value, s.color) for s in style.stops] == [
            (-0.6, "#ec4647"),
            (0.0, "#efefef"),
            (0.6, "#1b64be"),
        ]

    @pytest.mark.parametrize("kind", ["change", "divergence", "trend"])
    def test_signed_layers_need_their_extent(self, kind):
        with pytest.raises(ValueError, match="extent"):
            styles.raster_style(kind)


class TestSharedExtent:
    def test_symmetric_about_zero_so_grey_means_no_change(self):
        assert styles.symmetric_extent([(-0.4, 0.533)]) == pytest.approx(0.6)

    def test_one_scale_for_every_layer_in_the_run_so_they_compare(self):
        assert styles.symmetric_extent([(-0.4, 0.533), (-0.71, 0.2)]) == pytest.approx(0.8)

    def test_rounds_up_to_a_tenth(self):
        assert styles.symmetric_extent([(-0.1, 0.1)]) == pytest.approx(0.1)

    def test_a_layer_with_no_change_still_gets_a_scale(self):
        assert styles.symmetric_extent([(0.0, 0.0)]) == pytest.approx(0.1)

    def test_very_small_values_keep_their_own_scale(self):
        # A Landsat NDVI trend is a few thousandths per year.
        assert styles.symmetric_extent([(-0.0021, 0.0043)], step=0.001) == pytest.approx(0.005)


class TestZones:
    @pytest.mark.parametrize(("kind", "color"), [("opportunity", "#1b64be"), ("loss", "#ec4647")])
    def test_in_the_zone_in_its_colour_not_in_faint_grey(self, kind, color):
        style = styles.raster_style(kind)
        assert not style.interpolated
        in_zone, not_in = style.stops
        assert (in_zone.value, in_zone.color) == (1, color)
        assert (not_in.value, not_in.color) == (0, "#efefef")
        assert not_in.opacity < 1  # beneath it the map shows; blank cells stay blank

    def test_each_class_is_labelled_for_the_legend(self):
        style = styles.raster_style("opportunity")
        assert [s.label for s in style.stops] == ["opportunity zone", "not a zone"]


class TestAnchors:
    def test_alerts_are_red_and_say_alert_in_their_label(self):
        # Never colour alone: the label says ALERT too.
        assert styles.ANCHOR_ALERT_COLOR == "#dc3c3d"
        assert "ALERT" in styles.ANCHOR_LABEL_EXPRESSION

    def test_an_anchor_with_no_score_shows_why(self):
        assert '"not_judged"' in styles.ANCHOR_LABEL_EXPRESSION


def test_every_kind_the_engine_writes_has_a_style():
    from groundshift.outputs.gis import KINDS

    assert set(KINDS) <= set(styles.RASTER_KINDS)
