"""Распаковка вложенного архива без второй копии датасета на диске."""
from pathlib import Path
import struct
import zipfile
import zlib


def unpack(archive, directory):
    directory.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(archive) as outer:
        inner, = [name for name in outer.namelist() if name.endswith('.zip')]
        with outer.open(inner) as source:
            while source.read(4) == b'PK\x03\x04':
                _, flags, method, _, _, crc, size, _, name_len, extra_len = struct.unpack(
                    '<5H3I2H', source.read(26))
                name = source.read(name_len).decode()
                source.read(extra_len)
                if flags & 9 or method != zipfile.ZIP_STORED or size == 0xffffffff:
                    raise ValueError(f'Unsupported entry {name}')
                target = directory / Path(name).name
                print(name, size, flush=True)
                checksum = 0
                temp = target.with_suffix('.part')
                with temp.open('wb') as out:
                    while size:
                        chunk = source.read(min(size, 2**20))
                        if not chunk:
                            raise EOFError(name)
                        checksum = zlib.crc32(chunk, checksum)
                        out.write(chunk)
                        size -= len(chunk)
                if checksum != crc:
                    raise ValueError(f'CRC error in {name}')
                temp.replace(target)


if __name__ == '__main__':
    unpack(Path('bootcamp_w1_2027.zip'), Path('data'))
