from deadlock_solved import patches


def _post(title, date, *lines):
    return {"title": title, "link": title, "pub_date": date, "content": "<br>".join(lines)}


POSTS = [
    _post("Holiday", "2026-12-22T21:00:00Z", "The Broker is here!", "- Find him in the shop"),
    _post("Street Brawl Hotfix", "2026-12-19T00:00:00Z", "- Cost reduced from 5 to 4"),
    _post(
        "Minor Update", "2026-11-30T15:00:00Z",
        "[ Street Brawl ]", "- Rounds reduced from 5 to 3", "[ Heroes ]",
        "- Haze: Bullet damage reduced from 5 to 4.8", "- Fixed a bug with Haze",
    ),
]  # fmt: skip


class Client:
    def get_json(self, url, **_):
        return POSTS


def test_events_and_street_brawl_posts_do_not_start_a_new_balance():
    chosen, newer = patches.current(Client())
    assert chosen.title == "Minor Update" and chosen.changes == 1
    assert [p.title for p in newer] == ["Holiday", "Street Brawl Hotfix"]
