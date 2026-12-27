"""일부러 버그를 넣어, 테스트가 잡는지 본다. 통과한 것만으로는 쓸모 있는 테스트인지 모른다.

프로젝트의 사본에 버그를 하나씩 넣고 관련된 테스트를 돌린다. 원본은 건드리지 않는다.

    uv run python tests/planted_bugs.py            모두
    uv run python tests/planted_bugs.py join csv   파일 이름이나 설명에 이 말이 든 것만

코드를 고쳐서 right가 더는 없으면 test_planted_bugs.py가 알려준다. 그러면 목록도 함께 고친다.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent.parent
AT_ONCE = max(min((os.cpu_count() or 2) // 2, 6), 1)
SECONDS = 300

DATES = "test_dates.py"
ELEMENTARY = "test_elementary.py"
RANDOM = "test_random_work.py"
WRITING = "test_jsonl_writing.py"


@dataclass
class Bug:
    what: str
    file: str
    right: str
    wrong: str
    tests: tuple
    gpu: bool = False


BUGS = [
    Bug(
        "나눠 정렬할 때 구간의 첫 행을 하나 건너뜀",
        "sorted_runs.py",
        "low = int(before[owner[first - 1]])",
        "low = int(before[owner[first - 1]]) + 1",
        ("test_sort_and_join.py", RANDOM),
    ),
    Bug(
        "정렬 구간의 앞쪽 여유를 두지 않음",
        "sorted_runs.py",
        "places[starts + np.maximum(passed - 1, 0)]",
        "places[starts + passed]",
        ("test_sort_and_join.py", RANDOM),
    ),
    Bug(
        "정렬을 두 번 끊으면 처음에 내보낸 행의 수를 잊음",
        "sorted_runs.py",
        "[place, given + int(more)]",
        "[place, int(more)]",
        ("test_resume.py",),
    ),
    Bug(
        "키의 첫 행이 다른 키의 행을 앞 행으로 봄",
        "previous_rows.py",
        "    before[first] = -1\n",
        "",
        ("test_previous_rows.py", RANDOM),
    ),
    Bug(
        "latest()가 다른 키의 값을 가져옴",
        "previous_rows.py",
        "(seen > 0) & (place >= begins)",
        "seen > 0",
        ("test_previous_rows.py", RANDOM),
    ),
    Bug(
        "부호가 다른 NaN을 다른 키로 봄",
        "previous_rows.py",
        "if pc.any(unknown).as_py() else key",
        "if False else key",
        ("test_steps.py", RANDOM),
    ),
    Bug(
        "left join이 짝 없는 행을 버림",
        "steps/join.py",
        "counts = np.maximum(counts, 1)",
        "pass",
        ("test_sort_and_join.py", RANDOM),
    ),
    Bug(
        "짝이 여럿이면 첫 짝만 되풀이함",
        "steps/join.py",
        "index.begins[keys] + nth",
        "index.begins[keys]",
        ("test_sort_and_join.py", RANDOM),
    ),
    Bug(
        "청크를 넘으면 그룹의 순서가 뒤섞임",
        "steps/group_by.py",
        "rows_read += batch.num_rows",
        "pass",
        ("test_dataset.py", RANDOM),
    ),
    Bug(
        "행을 나눠 더할 때 뒤쪽 행의 번호를 앞쪽과 겹치게 매김",
        "steps/group_by.py",
        "batch.slice(half), rows_before + half",
        "batch.slice(half), rows_before",
        ("test_steps.py",),
    ),
    Bug(
        "0.0과 -0.0을 다른 키로 봄",
        "previous_rows.py",
        "pc.add(key, pa.scalar(0.0, key.type))",
        "key",
        ("test_steps.py", RANDOM),
    ),
    Bug(
        "두 열로 된 키의 번호를 32비트로 곱함",
        "previous_rows.py",
        "more = encoded.indices.to_numpy().astype(np.int64)",
        "more = encoded.indices.to_numpy()",
        ("test_steps.py",),
    ),
    Bug(
        "넘쳐서 반으로 나눌 때 가운데 행을 빠뜨림",
        "steps/step.py",
        "_halved(middle, last, work)",
        "_halved(middle + 1, last, work)",
        ("test_steps.py",),
    ),
    Bug(
        "모으던 행을 표식 뒤에 내보냄",
        "steps/holder.py",
        "if waiting and (is_mark or is_enough(size, rows)):",
        "if waiting and is_enough(size, rows):",
        ("test_steps.py", "test_resume.py"),
    ),
    Bug(
        "32비트 정수의 합계를 나눌 때 폭을 넓히지 않음",
        "exact_sum.py",
        "values = values.cast(pa.uint64() if",
        "values.cast(pa.uint64() if",
        ("test_steps.py",),
    ),
    Bug(
        "단계가 구성을 미리 구하며 기억한 것을 남김",
        "dataset.py",
        "copy.copy(step).run",
        "step.run",
        ("test_steps.py", "test_resume.py"),
    ),
    Bug(
        "정수 합계가 64비트를 넘어도 그냥 더함",
        "steps/group_by.py",
        "if bound >= 2**63:",
        "if False:",
        ("test_dataset.py",),
    ),
    Bug(
        "소수 합계에서 받아올림을 잊음",
        "exact_sum.py",
        "rest = (low >> BITS) + ((whole >> BITS) << shift)",
        "rest = (whole >> BITS) << shift",
        ("test_exact_sum.py",),
    ),
    Bug(
        "표준편차에서 큰 수의 받아올림을 잊음",
        "exact_sum.py",
        "value_here = (pieces[i] << shift) + carry",
        "value_here = pieces[i] << shift",
        ("test_statistics.py", "test_exact_sum.py"),
    ),
    Bug(
        "CSV의 따옴표 안에 든 따옴표 두 개를 칸의 끝으로 봄",
        "formats/csv/reader.py",
        "if at < len(data) and data[at] == 34:",
        "if False:",
        ("test_csv.py",),
    ),
    Bug(
        "JSONL에서 제어 문자의 길이를 잘못 잼",
        "formats/line_writing.py",
        "size += 1 if _short_escape(data[i]) else 5",
        "size += 1",
        (WRITING,),
    ),
    Bug(
        "JSONL에 NaN과 무한대를 그대로 적음",
        "formats/jsonl/writer.py",
        "pc.if_else(pc.is_finite(values), values, None)",
        "values",
        (WRITING,),
    ),
    Bug(
        "JSONL로 저장하는 표가 크면 앞부분을 되풀이함",
        "formats/jsonl/writer.py",
        "slice(first, count)",
        "slice(0, count)",
        (WRITING,),
    ),
    Bug(
        "객체에서 꺼낸 글자를 객체로 저장함",
        "expr.py",
        "return inside.get(self.at) if isinstance(inside, dict) else None",
        "return inside",
        (WRITING, "test_lists.py"),
    ),
    Bug(
        "붙인 표에서 온 객체를 글자로 저장함",
        "steps/join.py",
        "return added | known",
        "return known",
        (WRITING,),
    ),
    Bug(
        "이어 저장할 때 앞서 저장한 것을 지움",
        "formats/line_writing.py",
        'open(path, "ab" if ends else "wb")',
        'open(path, "wb")',
        ("test_resume.py", WRITING),
    ),
    Bug(
        "키가 다른 객체를 한 목록에 넣어도 막지 않음",
        "expr.py",
        "    if len(set(kinds)) > 1 and any(map(pa.types.is_nested, kinds)):",
        "    if False:",
        ("test_lists.py",),
    ),
    Bug(
        "GPU의 소수 합계에서 받아올림을 잊음",
        "gpu/exact_sum.py",
        "const i64 rest = (low >> BITS) + ((whole >> BITS) << place % BITS);",
        "const i64 rest = (whole >> BITS) << place % BITS;",
        ("test_exact_sum.py",),
        gpu=True,
    ),
    Bug(
        "GPU의 latest()가 키의 시작을 보지 않음",
        "gpu/previous_rows.py",
        "has_value || first[place] ? 2 * place + has_value : 0",
        "has_value ? 2 * place + has_value : 0",
        ("test_previous_rows.py", RANDOM),
        gpu=True,
    ),
    Bug(
        "GPU에서 중간부터 잘라 온 열로 객체를 만듦",
        "gpu/lists.py",
        "column.standing_alone().data for column in columns",
        "column.data for column in columns",
        ("test_lists.py",),
        gpu=True,
    ),
    Bug(
        "GPU의 목록 자르기가 빈 범위에서 음수를 냄",
        "gpu/lists.py",
        "sizes[row] = last > first ? last - first : 0;",
        "sizes[row] = last - first;",
        ("test_lists.py",),
        gpu=True,
    ),
    Bug(
        "여러 스레드가 나눈 글이 모두 첫 조각의 답을 냄",
        "text.py",
        "        rows = ends[first : last + 1], valid[first:last]\n        return _contains(",
        "        rows = ends[: last - first + 1], valid[: last - first]\n        return _contains(",
        ("test_text.py",),
    ),
    Bug(
        "바꾼 글을 담을 곳을 늘리면서 앞의 것을 잃음",
        "text.py",
        "larger[:to] = changed[:to]",
        "larger[: to // 2] = changed[: to // 2]",
        ("test_text.py",),
    ),
    Bug(
        "정규식에서 나중에 시작한 일치가 먼저 시작한 것을 이김",
        "patterns.py",
        "after += self._states[row[kind]]",
        "after[:0] = self._states[row[kind]]",
        ("test_text.py",),
    ),
    Bug(
        "더는 맞을 수 없는데도 글을 끝까지 읽음",
        "patterns.py",
        "if done and has_read:",
        "if True:",
        ("test_text.py",),
    ),
    Bug(
        "여러 스레드가 나눈 객체가 모두 첫 조각의 값을 냄",
        "json_text.py",
        "rows = ends[first : last + 1], valid[first:last]",
        "rows = ends[: last - first + 1], valid[: last - first]",
        ("test_lists.py",),
    ),
    Bug(
        "IPv4의 첫 조각을 뒤 조각으로 봄",
        "formats/pcap/cpu.py",
        "read16(data, ip + 6) & 0x1FFF == 0",
        "read16(data, ip + 6) & 0x3FFF == 0",
        ("test_pcap.py",),
    ),
    Bug(
        "IPv6 인증 헤더의 길이를 다른 헤더처럼 셈",
        "formats/pcap/cpu.py",
        "(np.int64(data[at + 1]) + 2) * 4",
        "(np.int64(data[at + 1]) + 1) * 8",
        ("test_pcap.py",),
    ),
    Bug(
        "잘린 TCP 옵션을 온전한 것처럼 냄",
        "formats/pcap/cpu.py",
        "            if at + size <= end:\n",
        "            if True:\n",
        ("test_pcap.py",),
    ),
    Bug(
        "PCAPNG에서 블록보다 긴 패킷 길이를 믿음",
        "formats/pcap/blocks.py",
        "if device >= len(devices) or captured > size - 32:",
        "if device >= len(devices):",
        ("test_pcapng.py",),
    ),
    Bug(
        "PCAPNG의 옛 패킷 블록에서 장치 번호의 자리를 틀림",
        "formats/pcap/blocks.py",
        "device = device >> 16 if big_endian else device & 0xFFFF",
        "device = device & 0xFFFF if big_endian else device >> 16",
        ("test_pcapng.py",),
    ),
    Bug(
        "%m과 %M을 바꿔 적은 날짜 형식을 받음",
        "dates.py",
        "elif not problem and written != sorted(written, reverse=True):",
        "elif False:",
        (DATES,),
    ),
    Bug(
        "날짜의 시간대에서 60분을 넘는 것을 받음",
        "dates.py",
        "or hours > 23 or minutes > 59:",
        "or hours > 23:",
        (DATES,),
    ),
    Bug(
        "못 읽은 날짜 중 가장 앞의 것을 알리지 않음",
        "dates.py",
        "unreadable(values[bad[0]], codes)",
        "unreadable(values[bad[-1]], codes)",
        (DATES,),
    ),
    Bug(
        "날짜를 읽다가 다음 행의 글자까지 봄",
        "dates.py",
        "while size < most and at + size < end and",
        "while size < most and",
        (DATES,),
    ),
    Bug(
        "나눠서 바꾼 숫자 시각의 오류가 엉뚱한 행을 가리킴",
        "dates.py",
        "return first + int(bad[0]) if len(bad)",
        "return int(bad[0]) if len(bad)",
        (DATES,),
    ),
    Bug(
        "소수로 적힌 시각을 반올림하지 않고 버림",
        "dates.py",
        "np.rint(np.where(good, part, 0) * unit.scale)",
        "np.trunc(np.where(good, part, 0) * unit.scale)",
        (DATES,),
    ),
    Bug(
        "0으로 나눈 정수 나머지에 값을 넣음",
        "elementary.py",
        "valid.append(pa.array(b != 0))",
        "pass",
        (ELEMENTARY,),
    ),
    Bug(
        "두 열을 쓰는 계산이 한쪽의 빈 값만 봄",
        "elementary.py",
        "one if bits is None else pc.and_(bits, one)",
        "one",
        (ELEMENTARY,),
    ),
    Bug(
        "GPU의 사인에서 π의 뒷자리를 잘못 옮겨 적음",
        "gpu/elementary.py",
        "lost = times * 2.02226624871116645580e-21;",
        "lost = times * 2.02226624871116645580e-20;",
        (ELEMENTARY,),
        gpu=True,
    ),
    Bug(
        "GPU가 날짜의 시간대에서 60분을 넘는 것을 받음",
        "gpu/dates.py",
        "|| hours > 23 || minutes > 59) return false;",
        "|| hours > 23) return false;",
        (DATES,),
        gpu=True,
    ),
    Bug(
        "음수로 나눌 때 부호를 바꾸지 않음",
        "formats/fixed_records.py",
        "values / -scalar",
        "values / scalar",
        ("test_special_files.py",),
    ),
    Bug(
        "덧붙인 값의 빈 값 표시를 무시함",
        "formats/fixed_records.py",
        "present[first:last] = ~same",
        "present[first:last] = True",
        ("test_special_files.py",),
    ),
    Bug(
        "새 모양의 각도를 1도 단위로 봄",
        "formats/las/reader.py",
        "scale=DEGREES",
        "scale=1.0",
        ("test_special_files.py",),
    ),
    Bug(
        "압축된 라이다의 둘째 묶음부터 자리가 어긋남",
        "formats/las/reader.py",
        "np.cumsum(sizes)",
        "np.cumsum(sizes) - 1",
        ("test_special_files.py",),
    ),
    Bug(
        "작은 IBM 소수를 반올림하지 않고 버림",
        "formats/segy/samples.py",
        "rest > half or rest == half and kept & 1",
        "False",
        ("test_special_files.py",),
    ),
    Bug(
        "길이가 다른 트레이스를 지나침",
        "formats/segy/reader.py",
        "if len(bad):",
        "if False:",
        ("test_special_files.py",),
    ),
    Bug(
        "줄 끝의 캐리지 리턴을 남김",
        "formats/fastq/cpu.py",
        "return end - 1 if end > begin and data[end - 1] == 13 else end",
        "return end",
        ("test_special_files.py",),
    ),
    Bug(
        "뒤쪽 조각의 잘못된 기록을 지나침",
        "formats/fastq/reader.py",
        "before += checked",
        "before = rows",
        ("test_special_files.py",),
    ),
    Bug(
        "이어지는 줄이 있는 값을 잘린 채로 줌",
        "formats/warc/cpu.py",
        "if before >= 0:",
        "if False:",
        ("test_special_files.py",),
    ),
    Bug(
        "같은 이름의 헤더 중 나중 것을 씀",
        "formats/warc/cpu.py",
        "if start[i, row] < 0:",
        "if True:",
        ("test_special_files.py",),
    ),
    Bug(
        "상한에 걸려 덜 푼 조각을 건너뜀",
        "formats/gunzip.py",
        "if state != WHOLE:",
        "if False:",
        ("test_special_files.py",),
    ),
    Bug(
        "이어 읽을 때 한 번 풀어 나온 것이 없으면 멈춤",
        "formats/gunzip.py",
        "while not self._ready:  # 풀었는데",
        "if not self._ready:  # 풀었는데",
        ("test_special_files.py",),
    ),
    Bug(
        "이어 읽을 때 건너뛸 양을 잊음",
        "formats/gunzip.py",
        "return [at, position - start, position]",
        "return [at, 0, position]",
        ("test_special_files.py",),
    ),
    Bug(
        "UTF-8이 아닌 바이트를 글자로 둠",
        "text.py",
        "if (known == valid).all():",
        "if True:",
        ("test_special_files.py",),
    ),
    Bug(
        "GPU에서 큰 자리부터 적힌 값을 거꾸로 읽음",
        "gpu/fields.py",
        "from[big ? size - 1 - i : i]",
        "from[i]",
        ("test_special_files.py",),
        gpu=True,
    ),
    Bug(
        "GPU에서 윤년을 틀림",
        "formats/warc/gpu.py",
        "year % 100 != 0 || year % 400 == 0",
        "year % 100 != 0",
        ("test_special_files.py",),
        gpu=True,
    ),
    Bug(
        "GPU에서 품질의 평균에 33을 빼지 않음",
        "formats/fastq/gpu.py",
        "total - 33 * length",
        "total",
        ("test_special_files.py",),
        gpu=True,
    ),
]

# 새 기능도 일부러 잘못 만들었을 때 독립적인 검사가 찾아야 한다.
BUGS += [
    Bug(
        "일치한 빈 글자를 찾지 못함",
        "text.py",
        "if 0 <= first <= last:",
        "if 0 <= first < last:",
        ("test_find.py::test_first_match_matches_python",),
    ),
    Bug(
        "토큰 목록의 행 사이 표시를 빠뜨림",
        "steps/blocks.py",
        "if seen or row:",
        "if seen and row:",
        ("test_blocks.py::test_blocks_span_rows_and_chunks",),
    ),
    Bug(
        "토큰화에서 특수 토큰을 언제나 빼버림",
        "tokenization.py",
        "add_special_tokens=special_tokens",
        "add_special_tokens=False",
        ("test_tokenization.py::test_tokens_match_tokenizer_and_keep_missing",),
    ),
    Bug(
        "GPU의 float32를 float64로 바꿔도 자료형이 남음",
        "gpu/fused.py",
        "return Value(widened.key, kind)",
        "return widened",
        ("test_fused.py::test_widened_float32_can_be_combined_with_float64",),
        gpu=True,
    ),
    Bug(
        "첫 청크 중간에서 멈추면 재개 위치를 기억하지 않음",
        "run.py",
        "if remember:\n                        remember(after, end)",
        "if False:\n                        remember(after, end)",
        ("test_resume.py::test_sort_can_checkpoint_when_head_stops_inside_first_chunk",),
    ),
    Bug(
        "나눠 읽은 조각 하나가 덜 차도 뒤를 이어 붙임",
        "formats/reading.py",
        "if filled == first:",
        "if True:",
        ("test_tuning.py",),
    ),
    Bug(
        "여러 번 훑어 섞을 때 두 구간에 같은 행이 들어감",
        "shuffling.py",
        "(col(key) < (number + 1) / passes)",
        "(col(key) < (number + 1.1) / passes)",
        ("test_shuffling.py",),
    ),
    Bug(
        "이어 할 때 섞던 방법을 잊음",
        "unfinished.py",
        "if self.load():\n                return number",
        "if False:\n                return number",
        ("test_shuffling.py",),
    ),
    Bug(
        "저장이 디스크가 아니라 할 일을 기다린 것을 느린 것으로 봄",
        "tuning.py",
        "return min(self.idle, key=self.idle.get)",
        "return max(self.idle, key=self.idle.get)",
        ("test_tuning.py",),
    ),
    Bug(
        "처음 설정을 다시 재지 않고 바꿈",
        "tuning.py",
        "if choice is None and self.best.choice != first:",
        "if False:",
        ("test_tuning.py",),
    ),
    Bug(
        "처음 설정을 다시 잰 값을 견주지 않음",
        "tuning.py",
        "if self.best.speed > trial.speed * WORTH_KEEPING:",
        "if True:",
        ("test_tuning.py",),
    ),
    Bug(
        "RAM 한도를 넘는 설정도 고름",
        "tuning.py",
        "self.ram_needed(choice) > self._ram",
        "False",
        ("test_tuning.py",),
    ),
    Bug(
        "GPU에서 미리 해석한 청크의 순서가 뒤바뀜",
        "gpu/engine.py",
        "waiting.popleft()",
        "waiting.pop()",
        ("test_tuning.py",),
        gpu=True,
    ),
]


# 사본이 아니라 설치된 패키지를 시험하면 모든 버그를 놓친 것으로 보인다.
RUN = """
import sys, gpuprep, pytest
assert gpuprep.__file__.startswith(sys.argv[1]), gpuprep.__file__
sys.exit(pytest.main(sys.argv[2:]))
"""


def run(tests, gpu, bug=None):
    """사본에서 돌린 pytest의 (종료 코드, 마지막 줄)."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder).resolve()
        for name in ("gpuprep", "tests"):
            ignored = shutil.ignore_patterns("__pycache__")
            shutil.copytree(ROOT / name, copy / name, ignore=ignored)
        shutil.copy(ROOT / "pyproject.toml", copy)
        if bug:
            path = copy / "gpuprep" / bug.file
            source = path.read_text(encoding="utf-8")
            path.write_text(source.replace(bug.right, bug.wrong), encoding="utf-8")
        chosen = [f"tests/{name}" for name in tests] + ["-k", "gpu" if gpu else "not gpu"]
        options = ["-q", "-x", "--no-header", "-p", "no:cacheprovider"]
        settings = {**os.environ, "PYTHONPATH": str(copy)}
        if not gpu:
            settings["CUDA_VISIBLE_DEVICES"] = ""
        try:
            done = subprocess.run(
                [sys.executable, "-c", RUN, str(copy), *options, *chosen],
                cwd=copy,
                env=settings,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=SECONDS,
            )
        except subprocess.TimeoutExpired:
            return None, f"{SECONDS}초 안에 끝나지 않음"
        lines = (done.stdout.strip() or done.stderr.strip() or "출력 없음").splitlines()
        return done.returncode, lines[-1]


def main(words):
    from conftest import has_gpu

    bugs = [bug for bug in BUGS if not words or any(w in bug.file + bug.what for w in words)]
    if importlib.util.find_spec("tokenizers") is None:
        missing = sum(bug.file == "tokenization.py" for bug in bugs)
        bugs = [bug for bug in bugs if bug.file != "tokenization.py"]
        if missing:
            print(f"tokenizers가 없어 {missing}개는 건너뜁니다. --extra text로 설치해 주세요")
    if not has_gpu():
        skipped = sum(bug.gpu for bug in bugs)
        bugs = [bug for bug in bugs if not bug.gpu]
        print(f"GPU가 없어 {skipped}개는 건너뜁니다")
    failed = 0
    with ThreadPoolExecutor(AT_ONCE) as pool:
        # 버그가 없는데도 실패하는 테스트는 무엇이든 잡은 것처럼 보인다.
        groups = list(dict.fromkeys((bug.tests, bug.gpu) for bug in bugs))
        clean = [pool.submit(run, *group) for group in groups]
        broken = [pool.submit(run, bug.tests, bug.gpu, bug) for bug in bugs]
        for (tests, _), future in zip(groups, clean, strict=True):
            code, last = future.result()
            if code != 0:
                failed += 1
                print(f"버그가 없는데 실패함: {', '.join(tests)} | {last}", flush=True)
        for bug, future in zip(bugs, broken, strict=True):
            code, last = future.result()
            # 1은 "실패한 테스트가 있음"이다. 다른 값은 테스트를 돌리지 못한 것이다.
            failed += code != 1
            print(f"{'잡음' if code == 1 else '놓침'}  {bug.file}: {bug.what} | {last}", flush=True)
    print(f"버그 {len(bugs)}개, 문제 {failed}개")
    return failed


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1:])))
