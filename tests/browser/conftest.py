import pytest
import streamlit as st


@pytest.fixture(autouse=True)
def fresh_caches():
    """Streamlit's caches are process-wide, so each test starts without another test's Store."""
    st.cache_resource.clear()
    st.cache_data.clear()
