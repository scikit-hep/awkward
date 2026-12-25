// BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

#define FILENAME(line) FILENAME_FOR_EXCEPTIONS("src/libawkward/builder/NumberBuilder.cpp", line)

#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "awkward/builder/Complex128Builder.h"
#include "awkward/builder/Float64Builder.h"
#include "awkward/builder/Int64Builder.h"
#include "awkward/builder/OptionBuilder.h"
#include "awkward/builder/UnionBuilder.h"

#include "awkward/builder/NumberBuilder.h"

namespace awkward {
  namespace {
    enum class NumberKind { signed_integer, unsigned_integer, floating };

    NumberKind
    number_kind(NumberType type) {
      if (type <= NumberType::int64) {
        return NumberKind::signed_integer;
      }
      else if (type <= NumberType::uint64) {
        return NumberKind::unsigned_integer;
      }
      else {
        return NumberKind::floating;
      }
    }

    int
    number_itemsize(NumberType type) {
      switch (type) {
        case NumberType::int8:
        case NumberType::uint8:
          return 1;
        case NumberType::int16:
        case NumberType::uint16:
        case NumberType::float16:
          return 2;
        case NumberType::int32:
        case NumberType::uint32:
        case NumberType::float32:
          return 4;
        default:
          return 8;
      }
    }

    NumberType
    signed_of_itemsize(int itemsize) {
      switch (itemsize) {
        case 1: return NumberType::int8;
        case 2: return NumberType::int16;
        case 4: return NumberType::int32;
        default: return NumberType::int64;
      }
    }

    NumberType
    floating_of_itemsize(int itemsize) {
      switch (itemsize) {
        case 2: return NumberType::float16;
        case 4: return NumberType::float32;
        default: return NumberType::float64;
      }
    }

    // Converts a float to IEEE 754 half-precision bits, rounding to nearest
    // even (as NumPy does).
    uint16_t
    float_to_half_bits(float value) {
      uint32_t x;
      std::memcpy(&x, &value, sizeof(x));
      uint32_t sign = (x >> 16) & 0x8000u;
      uint32_t mantissa = x & 0x007fffffu;
      int32_t exponent = (int32_t)((x >> 23) & 0xffu);

      if (exponent == 0xff) {
        // infinity or NaN (keep NaNs quiet)
        return (uint16_t)(sign | 0x7c00u | (mantissa != 0 ? 0x0200u | (mantissa >> 13) : 0u));
      }

      int32_t half_exponent = exponent - 127 + 15;
      if (half_exponent >= 0x1f) {
        // overflow to infinity
        return (uint16_t)(sign | 0x7c00u);
      }

      if (half_exponent <= 0) {
        // subnormal half or zero
        if (half_exponent < -10) {
          return (uint16_t)sign;
        }
        mantissa |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - half_exponent);
        uint32_t half_mantissa = mantissa >> shift;
        uint32_t remainder = mantissa & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (remainder > halfway  ||  (remainder == halfway  &&  (half_mantissa & 1u))) {
          half_mantissa++;
        }
        return (uint16_t)(sign | half_mantissa);
      }

      uint32_t half = sign | ((uint32_t)half_exponent << 10) | (mantissa >> 13);
      uint32_t remainder = mantissa & 0x1fffu;
      if (remainder > 0x1000u  ||  (remainder == 0x1000u  &&  (half & 1u))) {
        // a carry into the exponent is still correctly rounded
        half++;
      }
      return (uint16_t)half;
    }
  }

  const char*
  number_type_name(NumberType type) {
    switch (type) {
      case NumberType::int8: return "int8";
      case NumberType::int16: return "int16";
      case NumberType::int32: return "int32";
      case NumberType::int64: return "int64";
      case NumberType::uint8: return "uint8";
      case NumberType::uint16: return "uint16";
      case NumberType::uint32: return "uint32";
      case NumberType::uint64: return "uint64";
      case NumberType::float16: return "float16";
      case NumberType::float32: return "float32";
      case NumberType::float64: return "float64";
    }
    throw std::invalid_argument(
      std::string("unrecognized NumberType") + FILENAME(__LINE__));
  }

  NumberType
  promote_number_types(NumberType a, NumberType b) {
    if (a == b) {
      return a;
    }
    NumberKind akind = number_kind(a);
    NumberKind bkind = number_kind(b);
    int asize = number_itemsize(a);
    int bsize = number_itemsize(b);

    if (akind == bkind) {
      return asize >= bsize ? a : b;
    }

    if (akind == NumberKind::floating  ||  bkind == NumberKind::floating) {
      int floatsize = (akind == NumberKind::floating) ? asize : bsize;
      int intsize = (akind == NumberKind::floating) ? bsize : asize;
      // smallest float that holds every value of the integer type
      int needed = (intsize == 1) ? 2 : (intsize == 2) ? 4 : 8;
      return floating_of_itemsize(floatsize >= needed ? floatsize : needed);
    }

    // one signed and one unsigned integer
    int signedsize = (akind == NumberKind::signed_integer) ? asize : bsize;
    int unsignedsize = (akind == NumberKind::unsigned_integer) ? asize : bsize;
    if (unsignedsize < signedsize) {
      return signed_of_itemsize(signedsize);
    }
    else if (unsignedsize < 8) {
      return signed_of_itemsize(2 * unsignedsize);
    }
    else {
      return NumberType::float64;
    }
  }

  const BuilderPtr
  number_builder_fromempty(const BuilderOptions& options, NumberType type) {
    switch (type) {
      case NumberType::int8:
        return NumberBuilder<int8_t>::fromempty(options, type);
      case NumberType::int16:
        return NumberBuilder<int16_t>::fromempty(options, type);
      case NumberType::int32:
        return NumberBuilder<int32_t>::fromempty(options, type);
      case NumberType::int64:
        return Int64Builder::fromempty(options);
      case NumberType::uint8:
        return NumberBuilder<uint8_t>::fromempty(options, type);
      case NumberType::uint16:
        return NumberBuilder<uint16_t>::fromempty(options, type);
      case NumberType::uint32:
        return NumberBuilder<uint32_t>::fromempty(options, type);
      case NumberType::uint64:
        return NumberBuilder<uint64_t>::fromempty(options, type);
      case NumberType::float16:
      case NumberType::float32:
        return NumberBuilder<float>::fromempty(options, type);
      case NumberType::float64:
        return Float64Builder::fromempty(options);
    }
    throw std::invalid_argument(
      std::string("unrecognized NumberType") + FILENAME(__LINE__));
  }

  bool
  is_number_builder(const Builder* builder) {
    return dynamic_cast<const Int64Builder*>(builder)  ||
           dynamic_cast<const Float64Builder*>(builder)  ||
           dynamic_cast<const Complex128Builder*>(builder)  ||
           dynamic_cast<const NumberBuilder<int8_t>*>(builder)  ||
           dynamic_cast<const NumberBuilder<int16_t>*>(builder)  ||
           dynamic_cast<const NumberBuilder<int32_t>*>(builder)  ||
           dynamic_cast<const NumberBuilder<uint8_t>*>(builder)  ||
           dynamic_cast<const NumberBuilder<uint16_t>*>(builder)  ||
           dynamic_cast<const NumberBuilder<uint32_t>*>(builder)  ||
           dynamic_cast<const NumberBuilder<uint64_t>*>(builder)  ||
           dynamic_cast<const NumberBuilder<float>*>(builder);
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::fromempty(const BuilderOptions& options, NumberType type) {
    return std::make_shared<NumberBuilder<T>>(options,
                                              GrowableBuffer<T>::empty(options),
                                              type);
  }

  template <typename T>
  NumberBuilder<T>::NumberBuilder(const BuilderOptions& options,
                                  GrowableBuffer<T> buffer,
                                  NumberType type)
      : options_(options)
      , buffer_(std::move(buffer))
      , type_(type) { }

  template <typename T>
  NumberType
  NumberBuilder<T>::type() const {
    return type_;
  }

  template <typename T>
  const std::string
  NumberBuilder<T>::classname() const {
    return "NumberBuilder";
  };

  template <typename T>
  const std::string
  NumberBuilder<T>::to_buffers(BuffersContainer& container, int64_t& form_key_id) const {
    std::stringstream form_key;
    form_key << "node" << (form_key_id++);

    if (type_ == NumberType::float16) {
      uint16_t* out = reinterpret_cast<uint16_t*>(
        container.empty_buffer(form_key.str() + "-data",
        (int64_t)buffer_.length() * (int64_t)sizeof(uint16_t)));
      // a container that only needs the form returns no buffer
      if (out != nullptr) {
        std::vector<float> values((size_t)buffer_.length());
        buffer_.concatenate(reinterpret_cast<T*>(values.data()));
        for (size_t i = 0;  i < values.size();  i++) {
          out[i] = float_to_half_bits(values[i]);
        }
      }
    }
    else {
      buffer_.concatenate(
        reinterpret_cast<T*>(
          container.empty_buffer(form_key.str() + "-data",
          (int64_t)buffer_.length() * (int64_t)sizeof(T))));
    }

    return std::string("{\"class\": \"NumpyArray\", \"primitive\": \"")
           + number_type_name(type_) + "\", \"form_key\": \""
           + form_key.str() + "\"}";
  }

  template <typename T>
  int64_t
  NumberBuilder<T>::length() const {
    return (int64_t)buffer_.length();
  }

  template <typename T>
  void
  NumberBuilder<T>::clear() {
    buffer_.clear();
  }

  template <typename T>
  bool
  NumberBuilder<T>::active() const {
    return false;
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::null() {
    BuilderPtr out = OptionBuilder::fromvalids(options_, this->shared_from_this());
    out.get()->null();
    return out;
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::boolean(bool x) {
    BuilderPtr out = UnionBuilder::fromsingle(options_, this->shared_from_this());
    out.get()->boolean(x);
    return out;
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::integer(int64_t x) {
    return number(NumberValue::from_signed(NumberType::int64, x));
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::real(double x) {
    return number(NumberValue::from_floating(NumberType::float64, x));
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::complex(std::complex<double> x) {
    BuilderPtr out = std::make_shared<Complex128Builder>(
      options_,
      GrowableBuffer<T>::template copy_as<std::complex<double>>(buffer_));
    out.get()->complex(x);
    return out;
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::number(const NumberValue& x) {
    NumberType type = promote_number_types(type_, x.type);
    if (type == type_) {
      buffer_.append(x.as<T>());
      return nullptr;
    }
    BuilderPtr out = promoted(type);
    out.get()->number(x);
    return out;
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::promoted(NumberType type) const {
    switch (type) {
      case NumberType::int8:
        return std::make_shared<NumberBuilder<int8_t>>(
          options_, GrowableBuffer<T>::template copy_as<int8_t>(buffer_), type);
      case NumberType::int16:
        return std::make_shared<NumberBuilder<int16_t>>(
          options_, GrowableBuffer<T>::template copy_as<int16_t>(buffer_), type);
      case NumberType::int32:
        return std::make_shared<NumberBuilder<int32_t>>(
          options_, GrowableBuffer<T>::template copy_as<int32_t>(buffer_), type);
      case NumberType::int64:
        return std::make_shared<Int64Builder>(
          options_, GrowableBuffer<T>::template copy_as<int64_t>(buffer_));
      case NumberType::uint8:
        return std::make_shared<NumberBuilder<uint8_t>>(
          options_, GrowableBuffer<T>::template copy_as<uint8_t>(buffer_), type);
      case NumberType::uint16:
        return std::make_shared<NumberBuilder<uint16_t>>(
          options_, GrowableBuffer<T>::template copy_as<uint16_t>(buffer_), type);
      case NumberType::uint32:
        return std::make_shared<NumberBuilder<uint32_t>>(
          options_, GrowableBuffer<T>::template copy_as<uint32_t>(buffer_), type);
      case NumberType::uint64:
        return std::make_shared<NumberBuilder<uint64_t>>(
          options_, GrowableBuffer<T>::template copy_as<uint64_t>(buffer_), type);
      case NumberType::float16:
      case NumberType::float32:
        return std::make_shared<NumberBuilder<float>>(
          options_, GrowableBuffer<T>::template copy_as<float>(buffer_), type);
      case NumberType::float64:
        return std::make_shared<Float64Builder>(
          options_, GrowableBuffer<T>::template copy_as<double>(buffer_));
    }
    throw std::invalid_argument(
      std::string("unrecognized NumberType") + FILENAME(__LINE__));
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::datetime(int64_t x, const std::string& unit) {
    BuilderPtr out = UnionBuilder::fromsingle(options_, this->shared_from_this());
    out.get()->datetime(x, unit);
    return out;
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::timedelta(int64_t x, const std::string& unit) {
    BuilderPtr out = UnionBuilder::fromsingle(options_, this->shared_from_this());
    out.get()->timedelta(x, unit);
    return out;
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::string(const char* x, int64_t length, const char* encoding) {
    BuilderPtr out = UnionBuilder::fromsingle(options_, this->shared_from_this());
    out.get()->string(x, length, encoding);
    return out;
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::beginlist() {
    BuilderPtr out = UnionBuilder::fromsingle(options_, this->shared_from_this());
    out.get()->beginlist();
    return out;
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::endlist() {
    throw std::invalid_argument(
      std::string("called 'end_list' without 'begin_list' at the same level before it")
      + FILENAME(__LINE__));
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::begintuple(int64_t numfields) {
    BuilderPtr out = UnionBuilder::fromsingle(options_, this->shared_from_this());
    out.get()->begintuple(numfields);
    return out;
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::index(int64_t /* index */) {
    throw std::invalid_argument(
      std::string("called 'index' without 'begin_tuple' at the same level before it")
      + FILENAME(__LINE__));
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::endtuple() {
    throw std::invalid_argument(
      std::string("called 'end_tuple' without 'begin_tuple' at the same level before it")
      + FILENAME(__LINE__));
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::beginrecord(const char* name, bool check) {
    BuilderPtr out = UnionBuilder::fromsingle(options_, this->shared_from_this());
    out.get()->beginrecord(name, check);
    return out;
  }

  template <typename T>
  void
  NumberBuilder<T>::field(const char* /* key */, bool /* check */) {
    throw std::invalid_argument(
      std::string("called 'field' without 'begin_record' at the same level before it")
      + FILENAME(__LINE__));
  }

  template <typename T>
  const BuilderPtr
  NumberBuilder<T>::endrecord() {
    throw std::invalid_argument(
      std::string("called 'end_record' without 'begin_record' at the same level before it")
      + FILENAME(__LINE__));
  }

  template class EXPORT_TEMPLATE_INST NumberBuilder<int8_t>;
  template class EXPORT_TEMPLATE_INST NumberBuilder<int16_t>;
  template class EXPORT_TEMPLATE_INST NumberBuilder<int32_t>;
  template class EXPORT_TEMPLATE_INST NumberBuilder<uint8_t>;
  template class EXPORT_TEMPLATE_INST NumberBuilder<uint16_t>;
  template class EXPORT_TEMPLATE_INST NumberBuilder<uint32_t>;
  template class EXPORT_TEMPLATE_INST NumberBuilder<uint64_t>;
  template class EXPORT_TEMPLATE_INST NumberBuilder<float>;
}
