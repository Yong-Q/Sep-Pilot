"""The native peak ratio is dimensionless and independent of molar density."""
import pytest

from agents.cdft_result_facts import _outputs


def test_read_peak_ratios_from_exact_native_column():
    data = b'Molecule Average_density(mol/L) Max_density/bulk\n0 1.23 (60%) 2.4e1\n1 0.82 (40%) 8.1'
    facts = _outputs(data, ['Ar','Xe'])['components']
    assert facts['Ar']['max_density_over_bulk_dimensionless'] == 24
    assert facts['Xe']['max_density_over_bulk_dimensionless'] == 8.1
    assert facts['Ar']['density_mol_L'] == 1.23


@pytest.mark.parametrize('label,cell', [
    ('Peak_mol_L','25'),('Max_density/bulk','1 2'),('Max_density/bulk','nan'),
    ('Max_density/bulk','-1'),('Max_density/bulk','1e999'),('Max_density/bulk','')
])
def test_unknown_or_invalid_peaks_are_not_promoted(label,cell):
    data = f'Molecule Average_density(mol/L) {label}\n1 1.1 (100%) {cell}'.encode()
    assert 'max_density_over_bulk_dimensionless' not in _outputs(data,['Xe'])['components']['Xe']
