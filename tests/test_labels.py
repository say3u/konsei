from backend.labels import display_name, malignancy_for


def test_ham_codes_use_fixed_table():
    assert malignancy_for("mel") == "cancerous"
    assert malignancy_for("akiec") == "pre-cancerous"
    assert malignancy_for("nv") == "benign"


def test_fitzpatrick_cancers_are_flagged():
    assert malignancy_for("basal cell carcinoma") == "cancerous"
    assert malignancy_for("squamous cell carcinoma") == "cancerous"
    assert malignancy_for("melanoma") == "cancerous"
    assert malignancy_for("mycosis fungoides") == "cancerous"
    assert malignancy_for("actinic keratosis") == "pre-cancerous"


def test_unknown_labels_get_no_tag():
    # Better to show nothing than to wrongly call something benign.
    assert malignancy_for("psoriasis") is None
    assert malignancy_for("acne") is None


def test_display_name_falls_back_to_capitalized_label():
    assert display_name("lichen planus", None) == "Lichen planus"
    assert display_name("mel", {"mel": "Melanoma"}) == "Melanoma"
