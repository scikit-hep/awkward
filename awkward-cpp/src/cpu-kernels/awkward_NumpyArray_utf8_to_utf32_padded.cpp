// BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

#define FILENAME(line) FILENAME_FOR_EXCEPTIONS_C("src/cpu-kernels/awkward_NumpyArray_utf8_to_utf32_padded.cpp", line)

#include "awkward/kernels.h"
#include "awkward/unicode.h"


template <typename T>
ERROR awkward_NumpyArray_utf8_to_utf32_padded(
  const uint8_t* __restrict__ fromptr,
  const T* __restrict__ fromoffsets,
  int64_t offsetslength,
  int64_t maxcodepoints,
  uint32_t* __restrict__ toptr) {

  int64_t n_code_point = 0;

  // Each row decodes only its own [start, stop) bytes. An invalid leading byte
  // becomes U+FFFD and consumes one byte; a code point truncated by the end of
  // the row becomes U+FFFD and consumes the rest of the row. Continuation bytes
  // are masked, not validated.
  for (int64_t k_sublist = 0; k_sublist < offsetslength - 1; k_sublist++) {
    int64_t i_code_unit = (int64_t)fromoffsets[k_sublist];
    int64_t stop = (int64_t)fromoffsets[k_sublist + 1];
    int64_t n_code_point_sublist = 0;

    while (i_code_unit < stop) {
      if (fromptr[i_code_unit] < 0x80) {  // ASCII fast path
        toptr[n_code_point++] = fromptr[i_code_unit++];
        n_code_point_sublist++;
        continue;
      }
      // Parse a single codepoint
      int64_t code_point_width = (int64_t)utf8_codepoint_size(fromptr[i_code_unit]);
      if (code_point_width == 0) {
        toptr[n_code_point] = UTF8_REPLACEMENT_CHARACTER;
        code_point_width = 1;
      }
      else if (code_point_width > stop - i_code_unit) {
        toptr[n_code_point] = UTF8_REPLACEMENT_CHARACTER;
        code_point_width = stop - i_code_unit;
      }
      else {
        switch (code_point_width) {
        case 1:
          toptr[n_code_point] = ((uint32_t) fromptr[i_code_unit] & ~UTF8_ONE_BYTE_MASK);
          break;
        case 2:
          toptr[n_code_point] =
            ((uint32_t) fromptr[i_code_unit] & ~UTF8_TWO_BYTES_MASK) << 6 |
            ((uint32_t) fromptr[i_code_unit + 1] & ~UTF8_CONTINUATION_MASK);
          break;
        case 3:
          toptr[n_code_point] =
            ((uint32_t) fromptr[i_code_unit] & ~UTF8_THREE_BYTES_MASK) << 12 |
            ((uint32_t) fromptr[i_code_unit + 1] & ~UTF8_CONTINUATION_MASK) << 6 |
            ((uint32_t) fromptr[i_code_unit + 2] & ~UTF8_CONTINUATION_MASK);
          break;
        default:
          toptr[n_code_point] =
            ((uint32_t) fromptr[i_code_unit] & ~UTF8_FOUR_BYTES_MASK) << 18 |
            ((uint32_t) fromptr[i_code_unit + 1] & ~UTF8_CONTINUATION_MASK) << 12 |
            ((uint32_t) fromptr[i_code_unit + 2] & ~UTF8_CONTINUATION_MASK) << 6 |
            ((uint32_t) fromptr[i_code_unit + 3] & ~UTF8_CONTINUATION_MASK);
          break;
        }
      }
      n_code_point++;
      i_code_unit += code_point_width;
      n_code_point_sublist += 1;
    }

    // Zero pad the remaining characters
    for (int64_t j = n_code_point_sublist; j < maxcodepoints; j++) {
      toptr[n_code_point++] = 0;
    }
  }

  return success();
}

#define WRAPPER(FUNC, T) \
  ERROR FUNC(const uint8_t *fromptr, const T *fromoffsets, int64_t offsetslength, int64_t maxcodepoints, uint32_t *toptr) { \
    return awkward_NumpyArray_utf8_to_utf32_padded<T>(fromptr, fromoffsets, offsetslength, maxcodepoints, toptr); \
  }

WRAPPER(awkward_NumpyArray_utf8_to_utf32_padded_int32, int32_t)
WRAPPER(awkward_NumpyArray_utf8_to_utf32_padded_uint32, uint32_t)
WRAPPER(awkward_NumpyArray_utf8_to_utf32_padded_int64, int64_t)
