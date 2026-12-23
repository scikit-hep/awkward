// BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

#define FILENAME(line) FILENAME_FOR_EXCEPTIONS_C("src/cpu-kernels/awkward_NumpyArray_prepare_utf8_to_utf32_padded.cpp", line)

#include "awkward/kernels.h"
#include "awkward/unicode.h"


template <typename T>
ERROR awkward_NumpyArray_prepare_utf8_to_utf32_padded(
  const uint8_t* __restrict__ fromptr,
  const T* __restrict__ fromoffsets,
  int64_t offsetslength,
  int64_t* __restrict__ outmaxcodepoints) {

  *outmaxcodepoints = 0;

  // Each row decodes only its own [start, stop) bytes. An invalid leading byte
  // counts as one (replacement) code point of width 1; a code point truncated
  // by the end of the row counts as one and consumes the rest of the row.
  for (int64_t k_sublist = 0; k_sublist < offsetslength - 1; k_sublist++) {
    int64_t i_code_unit = (int64_t)fromoffsets[k_sublist];
    int64_t stop = (int64_t)fromoffsets[k_sublist + 1];
    int64_t n_code_point_sublist = 0;

    while (i_code_unit < stop) {
      if (fromptr[i_code_unit] < 0x80) {  // ASCII fast path
        i_code_unit++;
        n_code_point_sublist++;
        continue;
      }
      int64_t code_point_width = (int64_t)utf8_codepoint_size(fromptr[i_code_unit]);
      if (code_point_width == 0) {
        code_point_width = 1;
      }
      else if (code_point_width > stop - i_code_unit) {
        code_point_width = stop - i_code_unit;
      }
      i_code_unit += code_point_width;
      n_code_point_sublist += 1;
    }

    // Set largest substring length (in code points)
    *outmaxcodepoints = ( *outmaxcodepoints < n_code_point_sublist) ? n_code_point_sublist : *outmaxcodepoints;
  }

  return success();
}

#define WRAPPER(FUNC, T) \
  ERROR FUNC(const uint8_t *fromptr, const T *fromoffsets, int64_t offsetslength, int64_t *outmaxcodepoints) { \
    return awkward_NumpyArray_prepare_utf8_to_utf32_padded<T>(fromptr, fromoffsets, offsetslength, outmaxcodepoints); \
  }

WRAPPER(awkward_NumpyArray_prepare_utf8_to_utf32_padded_int32, int32_t)
WRAPPER(awkward_NumpyArray_prepare_utf8_to_utf32_padded_uint32, uint32_t)
WRAPPER(awkward_NumpyArray_prepare_utf8_to_utf32_padded_int64, int64_t)
