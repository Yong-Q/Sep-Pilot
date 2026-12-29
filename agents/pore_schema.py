"""Ordered Zeo++ CSV fields. Shared by dispatch, compilation and sandbox repair."""
FIELDS = {
    'cif_name': 'structure key (CIF stem)',
    'di_A': 'LCD, Å',
    'df_A': 'PLD, Å',
    'dif_A': 'largest included sphere along the free path, Å',
    'density_g_cm3': 'crystal density, g/cm³',
    'vsa_m2_cm3': 'm²/cm³',
    'gsa_m2_g': 'm²/g',
    'pore_vol_cm3_g': 'probe-occupiable accessible volume, POAV_cm^3/g, cm³/g',
    'void_fraction': 'POAV_Volume_fraction, dimensionless',
}
PORE_COLUMNS = tuple(FIELDS)
DIAMETERS = PORE_COLUMNS[:4]
SURFACE = PORE_COLUMNS[:7]
COLUMNS_BY_MODE = {'all': PORE_COLUMNS, 'diameters': DIAMETERS, 'surface': SURFACE}


def description(columns=PORE_COLUMNS):
    return ', '.join(f'{key} ({FIELDS[key]})' for key in PORE_COLUMNS if key in columns)
