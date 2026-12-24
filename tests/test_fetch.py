import pytest

from deadlock_solved import fetch
from deadlock_solved.http import ApiError


class Client:
    def __init__(self, reply):
        self.reply, self.params = reply, []

    def fetch_json(self, url, params, cost):
        self.params.append(params)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_no_matches_is_not_an_error():
    client = Client(ApiError(404, "url", '{"status":404,"error":"No matches found"}'))
    assert fetch._query(client, 0, 7200, 71, 76, [12]) == []


def test_other_errors_are_not_hidden():
    with pytest.raises(ApiError):
        fetch._query(Client(ApiError(404, "url", "Not Found")), 0, 7200, 81, None)


def test_data_rules_are_sent_and_checked_again():
    client = Client([])
    fetch._query(client, 0, 7200, 81, None)
    sent = client.params[0]
    assert (sent["match_mode"], sent["game_mode"]) == ("ranked", "normal")
    assert sent["min_average_badge"] == 81
    good = {"match_id": 1, "match_mode": "Ranked", "game_mode": "Normal", "average_badge": 90}
    for wrong in ({"match_mode": "Unranked"}, {"game_mode": "StreetBrawl"}, {"average_badge": 80}):
        with pytest.raises(RuntimeError):
            list(fetch._rows([good | wrong], 81))
