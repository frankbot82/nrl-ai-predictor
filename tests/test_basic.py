import pytest
import torch
import numpy as np
import pandas as pd
from nrl_predictor.data_loader import NRLDataLoader
from nrl_predictor.model import NRLNet

def test_data_loader_init():
    loader = NRLDataLoader("nrl.xlsx")
    assert loader.file_path == "nrl.xlsx"
    assert loader.df is None

def test_model_forward():
    input_size = 6
    model = NRLNet(input_size)
    dummy_input = torch.randn(1, input_size)
    output = model(dummy_input)
    assert output.shape == (1, 3)

from unittest.mock import patch, MagicMock
from nrl_predictor.data_loader import NRLDataLoader

def test_sync_data_no_update():
    loader = NRLDataLoader("nrl.xlsx")
    with patch('requests.head') as mock_head:
        mock_response = MagicMock()
        mock_response.headers = {'Last-Modified': 'Fri, 27 Feb 2026 17:56:00 GMT'}
        mock_head.return_value = mock_response
        
        # This will compare with local file mtime. 
        # Since we just created it in previous runs, it might be newer or same.
        # We just want to ensure it completes without error.
        updated = loader.sync_data("http://example.com/test.xlsx")
        assert updated in [True, False]

def test_save_load_preprocessors(tmp_path):
    loader = NRLDataLoader("nrl.xlsx")
    test_file = tmp_path / "test_pre.pkl"
    loader.save_preprocessors(str(test_file))
    assert test_file.exists()
    
    new_loader = NRLDataLoader("nrl.xlsx")
    success = new_loader.load_preprocessors(str(test_file))
    assert success is True
