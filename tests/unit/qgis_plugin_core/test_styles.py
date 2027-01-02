"""How each kind of layer is drawn. Colours are the dataviz reference palette,
checked with its validator: one-hue blue for magnitude; red to grey to blue
for change (loss red, gain blue, grey for none), and zones in the same red
and blue, so loss and gain read the same everywhere."""

import pytest

from qgis_plugin.groundshift_qgis import styles


class TestSuitability:
    def test_unsuitable_is_a_faint_veil_so_the_basemap_shows(self):
        # Most of a region scores 0; drawn in blue it buried borders and place
        # names. Faint grey still tells it apart from blank (no data).
        first = styles.raster_style("suitability").stops[0]
        assert (first.value, first.color, first.label) == (0.0, "#efefef", "0: unsuitable")
        assert first.opacity == styles.NOT_OPACITY < 1

    def test_where_the_crop_can_grow_one_hue_light_to_dark(self):
        blues = styles.raster_style("suitability").stops[1:]
        assert [(b.value, b.color) for b in blues] == [
            (0.01, "#84b9f3"),
            (0.25, "#519ced"),
            (0.5, "#257de0"),
            (0.75, "#1757ac"),
            (1.0, "#0e3d7e"),
        ]
        assert all(b.opacity == 1 for b in blues)

    def test_the_key_says_what_each_shade_means_in_numbers_not_invented_classes(self):
        # No "marginal" or "good": those would need cited cut-offs.
        labels = [s.label for s in styles.raster_style("suitability").stops]
        assert labels == ["0: unsuitable", "just above 0", "0.25", "0.5", "0.75", "1: optimal"]


class TestOpacity:
    @pytest.mark.parametrize("kind", ["suitability", "opportunity", "loss"])
    def test_grids_let_the_basemap_show_through(self, kind):
        assert styles.raster_style(kind).layer_opacity == styles.GRID_OPACITY == 0.75

    def test_signed_grids_too(self):
        assert styles.raster_style("change", extent=0.5).layer_opacity == 0.75

    def test_not_a_zone_and_unsuitable_share_one_veil(self):
        not_in = styles.raster_style("loss").stops[1]
        assert not_in.opacity == styles.NOT_OPACITY


class TestLabels:
    def test_labels_have_a_white_halo_to_read_over_any_colour(self):
        assert styles.LABEL_HALO_COLOR == "#ffffff"
        assert styles.LABEL_HALO_MM > 0


class TestChange:
    def test_red_for_loss_grey_for_none_blue_for_gain(self):
        style = styles.raster_style("change", extent=0.6)
        assert [(s.value, s.color) for s in style.stops] == [
            (-0.6, "#ec4647"),
            (0.0, "#efefef"),
            (0.6, "#1b64be"),
        ]

    @pytest.mark.parametrize("kind", ["change", "divergence", "trend"])
    def test_no_change_is_the_faint_veil_so_the_basemap_shows(self, kind):
        # Most cells barely change; drawn solid grey, they hid the whole region.
        low, middle, high = styles.raster_style(kind, extent=0.6).stops
        assert middle.opacity == styles.NOT_OPACITY
        assert low.opacity == high.opacity == 1

    @pytest.mark.parametrize(
        ("kind", "labels"),
        [
            (
                "change",
                ["-0.6 or less: less suitable", "0: no change", "+0.6 or more: more suitable"],
            ),
            ("trend", ["-0.6 or less: browning", "0: no trend", "+0.6 or more: greening"]),
            (
                "divergence",
                [
                    "-0.6 or less: score below the greenness seen",
                    "0: score equals the greenness",
                    "+0.6 or more: score above the greenness seen",
                ],
            ),
        ],
    )
    def test_the_key_says_what_each_end_means(self, kind, labels):
        assert [s.label for s in styles.raster_style(kind, extent=0.6).stops] == labels

    def test_the_scale_ignores_the_most_extreme_two_percent_at_each_end(self):
        # QGIS's own default range for its cumulative count cut: one extreme
        # cell (ssp585 2081-2100 reached +0.97 where most change is under 0.3)
        # would otherwise wash every other cell out to grey.
        assert styles.CUMULATIVE_CUT == (0.02, 0.98)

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
