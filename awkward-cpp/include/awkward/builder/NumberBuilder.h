// BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

#ifndef AWKWARD_NUMBERBUILDER_H_
#define AWKWARD_NUMBERBUILDER_H_

#include <string>

#include "awkward/common.h"
#include "awkward/BuilderOptions.h"
#include "awkward/GrowableBuffer.h"
#include "awkward/builder/Builder.h"

namespace awkward {

  /// @brief Returns an empty builder for numbers of type `type`: an
  /// Int64Builder for `int64`, a Float64Builder for `float64` and a
  /// NumberBuilder otherwise.
  EXPORT_SYMBOL const BuilderPtr
    number_builder_fromempty(const BuilderOptions& options, NumberType type);

  /// @brief Returns true if `builder` accumulates numbers: an
  /// Int64Builder, Float64Builder, Complex128Builder or NumberBuilder.
  EXPORT_SYMBOL bool
    is_number_builder(const Builder* builder);

  /// @class NumberBuilder
  ///
  /// @brief Builder node that accumulates numbers of one NumPy type other
  /// than `int64` and `float64` (those are Int64Builder and Float64Builder).
  ///
  /// `T` is the storage type. `float16` numbers are stored as `float` and
  /// only converted to half precision in #to_buffers.
  ///
  /// When a number of another type is appended, the data are copied into a
  /// builder of the type `np.result_type` gives for the two types.
  template <typename T>
  class EXPORT_SYMBOL NumberBuilder: public Builder {
  public:
    /// @brief Create an empty NumberBuilder for numbers of type `type`.
    static const BuilderPtr
      fromempty(const BuilderOptions& options, NumberType type);

    /// @brief Create a NumberBuilder from a full set of parameters.
    ///
    /// @param options Configuration options for building an array.
    /// @param buffer Contains the accumulated numbers.
    /// @param type The NumPy type of the numbers.
    NumberBuilder(const BuilderOptions& options,
                  GrowableBuffer<T> buffer,
                  NumberType type);

    /// @brief The NumPy type of the accumulated numbers.
    NumberType
      type() const;

    /// @brief User-friendly name of this class: `"NumberBuilder"`.
    const std::string
      classname() const override;

    const std::string
      to_buffers(BuffersContainer& container, int64_t& form_key_id) const override;

    int64_t
      length() const override;

    void
      clear() override;

    bool
      active() const override;

    const BuilderPtr
      null() override;

    const BuilderPtr
      boolean(bool x) override;

    const BuilderPtr
      integer(int64_t x) override;

    const BuilderPtr
      real(double x) override;

    const BuilderPtr
      complex(std::complex<double> x) override;

    const BuilderPtr
      number(const NumberValue& x) override;

    const BuilderPtr
      datetime(int64_t x, const std::string& unit) override;

    const BuilderPtr
      timedelta(int64_t x, const std::string& unit) override;

    const BuilderPtr
      string(const char* x, int64_t length, const char* encoding) override;

    const BuilderPtr
      beginlist() override;

    const BuilderPtr
      endlist() override;

    const BuilderPtr
      begintuple(int64_t numfields) override;

    const BuilderPtr
      index(int64_t index) override;

    const BuilderPtr
      endtuple() override;

    const BuilderPtr
      beginrecord(const char* name, bool check) override;

    void
      field(const char* key, bool check) override;

    const BuilderPtr
      endrecord() override;

    const BuilderOptions&
      options() const { return options_; }

  private:
    /// @brief Copies the accumulated numbers into an empty builder of type
    /// `type`, which must be at least as wide as #type.
    const BuilderPtr
      promoted(NumberType type) const;

    const BuilderOptions options_;
    GrowableBuffer<T> buffer_;
    const NumberType type_;
  };

}

#endif // AWKWARD_NUMBERBUILDER_H_
