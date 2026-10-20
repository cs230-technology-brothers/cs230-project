"""Every source module has to declare itself consistently, whoever wrote it."""

import re

import pytest

from rogue_data.source import PROVENANCES, ROLES, HfFiles, UrlFile, all_ids, declaration, load


@pytest.mark.parametrize("source_id", all_ids())
def test_declaration(source_id):
    source = declaration(source_id)
    assert source.id == source_id
    assert source.roles and set(source.roles) <= set(ROLES)
    assert source.provenance in PROVENANCES
    assert source.url.startswith("https://")
    assert source.license and source.attribution and source.notes
    assert len(source.notes) <= 600 and len(source.split_key or "") <= 400, "say less: caveats, not narration"
    assert source.download, "a source without files cannot be reproduced"
    for item in source.download:
        if isinstance(item, HfFiles):
            assert item.paths and re.fullmatch(r"[0-9a-f]{40}", item.revision), "pin a commit sha, not a branch"
        else:
            assert isinstance(item, UrlFile) and re.fullmatch(r"[0-9a-f]{64}", item.sha256)
    if source.license.lower().startswith("none"):
        assert not source.redistribute, "unlicensed data stays local"


@pytest.mark.parametrize("source_id", all_ids())
def test_extract_is_declared(source_id):
    assert callable(load(source_id)[1])
