meta:
  id: swan_file
  title: SWAN Bivector Container Format
  file-extension: swan
  endian: le
  license: MIT
doc: |
  SWAN binary format representation for bivector model weights.
  Supports optional JSON metadata catalog headers followed by packed Float32 bivector channels.
seq:
  - id: header_len
    type: u8
    doc: Length of JSON header catalog in bytes. If 0 or omitted, payload is raw Float32 data.
  - id: catalog_json
    type: str
    encoding: UTF-8
    size: header_len
    if: is_structured
    doc: Optional UTF-8 JSON metadata containing catalog parameters and tensor info.
  - id: bivectors
    type: f4
    repeat: eos
    doc: Continuous array of Float32 bivector coefficients (typically vocabulary_size * 35).
instances:
  is_structured:
    value: header_len > 0 and header_len < _io.size - 8
    doc: Evaluates whether the header contains a valid JSON catalog block.