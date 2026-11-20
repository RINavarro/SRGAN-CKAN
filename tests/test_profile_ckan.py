from tools.profile_ckan import parse_profile, parameter_stats
import pytest
import torch
from torch import nn


def test_parse_profile():
    assert parse_profile('2,3,4') == (2, 3, 4)
    with pytest.raises(Exception):
        parse_profile('2,0,3')


def test_parameter_stats():
    model = nn.Linear(3, 2)
    total, trainable, pbytes, bbytes = parameter_stats(model)
    assert total == trainable == 8
    assert pbytes == 8 * 4
    assert bbytes == 0
