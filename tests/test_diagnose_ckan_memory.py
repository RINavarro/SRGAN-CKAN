from tools.diagnose_ckan_memory import inspect


def test_cpu_small_diagnostic():
    result = inspect(profile=(2,), height=4, width=4, device='cpu',
                     projector_type='linear')
    assert result['parameters'] > 0
    assert result['output_shape'] == [1, 3, 8, 8]
    assert result['saved_tensor_volume_mib'] >= 0
    assert result['peak_forward_mib'] is None
    assert result['modules']
