"""차례로 쌓는 표들. RAM에 정한 만큼만 두고 나머지는 디스크로 보낸다."""


class Pile:
    def __init__(self, scratch, limit):
        self.tables = []
        self._scratch = scratch
        self._limit = limit
        # 표마다, 파일로 남긴 곳(Shelf의 자리). 남기지 않았으면 None.
        self._places = []
        self._on_disk = 0
        self._in_ram = 0

    @property
    def is_on_disk(self):
        return self._on_disk > 0

    def add(self, table):
        self.tables.append(table)
        self._places.append(None)
        self._in_ram += table.nbytes
        if self._in_ram > self._limit:
            self._to_disk()

    def _to_disk(self):
        rest = range(self._on_disk, len(self.tables))
        new = [i for i in rest if self._places[i] is None or self._scratch.gave_up]
        # 이어 할 때 쓰려고 이미 남긴 것은 다시 적지 않는다.
        for i in set(rest) - set(new):
            self.tables[i] = self._scratch.load(self._places[i])
        stored = self._scratch.store([self.tables[i] for i in new])
        for i, (table, place) in zip(new, stored, strict=True):
            self.tables[i], self._places[i] = table, place
        self._on_disk = len(self.tables)
        self._in_ram = 0

    def keep(self):
        """모두 파일에 남기고 그 자리들을 돌려준다. RAM에 있던 표는 계속 RAM에서 쓴다."""
        new = [i for i, place in enumerate(self._places) if place is None]
        places = self._scratch.keep([self.tables[i] for i in new])
        # 남기지 못했으면 돌려받는 것이 없다.
        for i, place in zip(new, places, strict=False):
            self._places[i] = place
        return list(self._places)

    def restore(self, places):
        """전에 keep()이 돌려준 것으로 되돌린다."""
        self.tables = [self._scratch.load(place) for place in places]
        self._places = list(places)
        self._on_disk = len(places)

    def let_go(self, size):
        if self._on_disk:
            self._scratch.let_go(size)
