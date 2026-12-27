"""소리 파일 읽기. 파일 하나가 한 행이다."""

import pyarrow as pa

from gpuprep.audio_heads import measured
from gpuprep.formats.whole_files import WholeFiles


class AudioReader(WholeFiles):
    content = "audio"
    schema = pa.schema(
        [
            ("path", pa.string()),
            ("sample_rate", pa.int64()),
            ("channels", pa.int64()),
            ("seconds", pa.float64()),
            ("audio", pa.binary()),
        ]
    )
    measure = staticmethod(measured)
