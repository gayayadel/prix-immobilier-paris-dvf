import pandas as pd

from dvf_paris.clean import filter_outliers, to_sales


def _row(mut, type_local, surface=None, valeur=500_000.0, nature="Vente"):
    return {
        "id_mutation": mut,
        "date_mutation": "2024-03-01",
        "nature_mutation": nature,
        "valeur_fonciere": valeur,
        "code_commune": 75111,
        "type_local": type_local,
        "surface_reelle_bati": surface,
        "nombre_pieces_principales": 2 if type_local == "Appartement" else 0,
        "nombre_lots": 2,
        "longitude": 2.38,
        "latitude": 48.86,
    }


def test_to_sales_keeps_only_single_apartment_sales():
    raw = pd.DataFrame(
        [
            # Appartement + cave : gardé, avec 1 dépendance.
            _row("A", "Appartement", 50.0),
            _row("A", "Dépendance"),
            # Deux appartements dans la même vente : prix non attribuable, exclu.
            _row("B", "Appartement", 30.0),
            _row("B", "Appartement", 40.0),
            # Appartement + local commercial : exclu.
            _row("C", "Appartement", 60.0),
            _row("C", "Local industriel. commercial ou assimilé", 100.0),
            # Échange : exclu.
            _row("D", "Appartement", 45.0, nature="Echange"),
        ]
    )
    sales = to_sales(raw)
    assert sales["id_mutation"].tolist() == ["A"]
    row = sales.iloc[0]
    assert row["nb_dependances"] == 1
    assert row["arrondissement"] == 11
    assert row["prix_m2"] == 10_000


def test_filter_outliers_removes_implausible_sales():
    sales = pd.DataFrame(
        {
            "surface": [50, 5, 50, 50],
            "pieces": [2, 1, 2, 2],
            "prix": [500_000, 60_000, 50_000, 500_000],
            "prix_m2": [10_000, 12_000, 1_000, 10_000],
            "arrondissement": [11, 11, 11, 11],
            "latitude": [48.86, 48.86, 48.86, None],
            "longitude": [2.38, 2.38, 2.38, 2.38],
        }
    )
    assert len(filter_outliers(sales)) == 1
