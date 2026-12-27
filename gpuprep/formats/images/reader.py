"""그림 파일 읽기. 파일 하나가 한 행이다."""

import pyarrow as pa

from gpuprep.formats.whole_files import WholeFiles
from gpuprep.images import measured


class ImageReader(WholeFiles):
    content = "image"
    schema = pa.schema(
        [
            ("path", pa.string()),
            ("width", pa.int64()),
            ("height", pa.int64()),
            ("image", pa.binary()),
        ]
    )
    measure = staticmethod(measured)
