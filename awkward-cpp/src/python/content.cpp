// BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

#define FILENAME(line) FILENAME_FOR_EXCEPTIONS("src/python/content.cpp", line)

#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <pybind11/chrono.h>
#include <iterator>
#include <math.h>

#include "awkward/python/content.h"
#include "awkward/python/util.h"


using namespace pybind11::literals;

////////// ArrayBuilder
bool
builder_fromiter_iscomplex(const py::handle& obj) {
  return PyComplex_Check(obj.ptr());
}

// Looked up once, because every iterable element is checked against it.
static PyTypeObject*
builder_fromiter_numpy_void() {
  PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::object> storage;
  return reinterpret_cast<PyTypeObject*>(storage.call_once_and_store_result([]() {
    return py::module::import("numpy").attr("void");
  }).get_stored().ptr());
}

void
builder_datetime(ak::ArrayBuilder& self, const py::handle& obj) {
  if (py::isinstance<py::str>(obj)) {
    auto date_time = py::module::import("numpy").attr("datetime64")(obj);
    auto ptr = date_time.attr("astype")(py::module::import("numpy").attr("int64"));
    auto units = py::str(py::module::import("numpy").attr("dtype")(date_time)).cast<std::string>();
    self.datetime(ptr.cast<int64_t>(), units);
  }
  else if (py::isinstance(obj, py::module::import("numpy").attr("datetime64"))) {
    auto ptr = obj.attr("astype")(py::module::import("numpy").attr("int64"));
    self.datetime(ptr.cast<int64_t>(), py::str(obj.attr("dtype")));
  }
  else if (py::isinstance(obj, py::module::import("datetime").attr("datetime"))) {
    auto datetime = py::module::import("datetime");
    auto time_since_epoch = obj - datetime.attr("datetime")(1970, 1, 1, 0, 0, 0);
    auto resolution_microseconds = datetime.attr("timedelta")("microseconds"_a=1);
    auto time_since_epoch_us = time_since_epoch.attr("__floordiv__")(resolution_microseconds).cast<int64_t>();
    self.datetime(time_since_epoch_us, "datetime64[us]");
  }
  else if (py::isinstance(obj, py::module::import("datetime").attr("date"))) {
    auto datetime = py::module::import("datetime");
    auto time_since_epoch = obj - datetime.attr("date")(1970, 1, 1);
    auto resolution_days = datetime.attr("timedelta")("days"_a=1);
    auto time_since_epoch_days = time_since_epoch.attr("__floordiv__")(resolution_days).cast<int64_t>();
    self.datetime(time_since_epoch_days, "datetime64[D]");
  }
  else if (py::isinstance(obj, py::module::import("datetime").attr("time"))) {
    auto datetime = py::module::import("datetime");
    auto time_since_midnight = datetime.attr("timedelta")(
        "hours"_a=obj.attr("hour"),
        "minutes"_a=obj.attr("minute"),
        "seconds"_a=obj.attr("second")
    );
    auto resolution_microseconds = datetime.attr("timedelta")("microseconds"_a=1);
    auto time_since_midnight_us = time_since_midnight.attr("__floordiv__")(resolution_microseconds).cast<int64_t>();
    self.datetime(time_since_midnight_us, "datetime64[us]");
  }
  else {
    throw std::invalid_argument(
      std::string("cannot convert ")
      + obj.attr("__repr__")().cast<std::string>() + std::string(" (type ")
      + obj.attr("__class__").attr("__name__").cast<std::string>()
      + std::string(") to an array element") + FILENAME(__LINE__));
  }
}

void
builder_timedelta(ak::ArrayBuilder& self, const py::handle& obj) {
  if (py::isinstance<py::str>(obj)) {
    auto date_time = py::module::import("numpy").attr("timedelta64")(obj);
    auto ptr = date_time.attr("astype")(py::module::import("numpy").attr("int64"));
    auto units = py::str(py::module::import("numpy").attr("dtype")(date_time)).cast<std::string>();
    self.timedelta(ptr.cast<int64_t>(), units);
  }
  else if (py::isinstance(obj, py::module::import("numpy").attr("timedelta64"))) {
    auto ptr = obj.attr("astype")(py::module::import("numpy").attr("int64"));
    self.timedelta(ptr.cast<int64_t>(), py::str(obj.attr("dtype")));
  }
  else if (py::isinstance(obj, py::module::import("datetime").attr("timedelta"))) {
    auto interval_us = obj.cast<std::chrono::microseconds>();
    self.timedelta(interval_us.count(), "timedelta64[us]");
  }
  else {
    throw std::invalid_argument(
      std::string("cannot convert ")
      + obj.attr("__repr__")().cast<std::string>() + std::string(" (type ")
      + obj.attr("__class__").attr("__name__").cast<std::string>()
      + std::string(") to an array element") + FILENAME(__LINE__));
  }
}

// Nesting, and tolist()/to_list() that never bottom out, recurse until the stack overflows.
// Neither Py_EnterRecursiveCall's C-level limit nor a raised sys.getrecursionlimit() stays
// below the stack's capacity for these frames, so the depth is also capped at CPython's
// default recursion limit.
static thread_local int builder_fromiter_depth = 0;
static const int builder_fromiter_max_depth = 1000;

struct builder_fromiter_depth_guard {
  builder_fromiter_depth_guard() {
    if (builder_fromiter_depth >= std::min(Py_GetRecursionLimit(), builder_fromiter_max_depth)) {
      PyErr_SetString(PyExc_RecursionError, (
        std::string("maximum recursion depth exceeded in ak.from_iter")
        + FILENAME(__LINE__)).c_str());
      throw py::error_already_set();
    }
    builder_fromiter_depth++;
  }
  ~builder_fromiter_depth_guard() {
    builder_fromiter_depth--;
  }
};

// NumPy scalar types whose dtype the builder keeps, in the same order as
// builder_fromiter_number_types. Looked up once, because every iterable
// element is checked against them.
static const ak::NumberType builder_fromiter_number_types[] = {
  ak::NumberType::int8, ak::NumberType::int16, ak::NumberType::int32,
  ak::NumberType::int64, ak::NumberType::uint8, ak::NumberType::uint16,
  ak::NumberType::uint32, ak::NumberType::uint64, ak::NumberType::float16,
  ak::NumberType::float32, ak::NumberType::float64
};

static PyObject*
builder_fromiter_numpy_number_types() {
  PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::tuple> storage;
  return storage.call_once_and_store_result([]() {
    py::module numpy = py::module::import("numpy");
    py::tuple out(std::size(builder_fromiter_number_types));
    for (size_t i = 0;  i < std::size(builder_fromiter_number_types);  i++) {
      out[i] = numpy.attr(ak::number_type_name(builder_fromiter_number_types[i]));
    }
    return out;
  }).get_stored().ptr();
}

static void
builder_fromiter_append_number(ak::ArrayBuilder& self,
                               const py::handle& obj,
                               ak::NumberType type) {
  py::object value = py::reinterpret_borrow<py::object>(obj);
  if (type <= ak::NumberType::int64) {
    self.number(ak::NumberValue::from_signed(type, py::int_(value).cast<int64_t>()));
  }
  else if (type <= ak::NumberType::uint64) {
    self.number(ak::NumberValue::from_unsigned(type, py::int_(value).cast<uint64_t>()));
  }
  else {
    self.number(ak::NumberValue::from_floating(type, py::float_(value).cast<double>()));
  }
}

// Appends `obj` and returns true if its type is exactly one of the NumPy
// scalar types in builder_fromiter_number_types.
static bool
builder_fromiter_numpy_number(ak::ArrayBuilder& self, const py::handle& obj) {
  PyObject* types = builder_fromiter_numpy_number_types();
  PyObject* type = reinterpret_cast<PyObject*>(Py_TYPE(obj.ptr()));
  for (size_t i = 0;  i < std::size(builder_fromiter_number_types);  i++) {
    if (type == PyTuple_GET_ITEM(types, (Py_ssize_t)i)) {
      builder_fromiter_append_number(self, obj, builder_fromiter_number_types[i]);
      return true;
    }
  }
  return false;
}

// Appends any other np.integer or np.floating scalar (such as np.longlong
// or a subclass), choosing its NumberType from its dtype.
static void
builder_fromiter_number(ak::ArrayBuilder& self, const py::handle& obj) {
  py::object dtype = obj.attr("dtype");
  std::string kind = dtype.attr("kind").cast<std::string>();
  int64_t itemsize = dtype.attr("itemsize").cast<int64_t>();
  if (kind == "f"  &&  itemsize > 8) {
    // extended precision (np.longdouble) has no builder; keep it as float64
    self.real(py::float_(py::reinterpret_borrow<py::object>(obj)).cast<double>());
    return;
  }
  ak::NumberType type;
  if (kind == "i") {
    type = itemsize == 1 ? ak::NumberType::int8 :
           itemsize == 2 ? ak::NumberType::int16 :
           itemsize == 4 ? ak::NumberType::int32 : ak::NumberType::int64;
  }
  else if (kind == "u") {
    type = itemsize == 1 ? ak::NumberType::uint8 :
           itemsize == 2 ? ak::NumberType::uint16 :
           itemsize == 4 ? ak::NumberType::uint32 : ak::NumberType::uint64;
  }
  else {
    type = itemsize == 2 ? ak::NumberType::float16 :
           itemsize == 4 ? ak::NumberType::float32 : ak::NumberType::float64;
  }
  builder_fromiter_append_number(self, obj, type);
}

void
builder_fromiter(ak::ArrayBuilder& self, const py::handle& obj) {
  builder_fromiter_depth_guard guard;
  if (obj.is(py::none())) {
    self.null();
  }
  else if (py::isinstance<py::bool_>(obj)) {
    self.boolean(obj.cast<bool>());
  }
  else if (py::isinstance<py::int_>(obj)) {
    self.integer(obj.cast<int64_t>());
  }
  else if (py::isinstance<py::float_>(obj)) {
    self.real(obj.cast<double>());
  }
  else if (builder_fromiter_numpy_number(self, obj)) {
    // appended with its NumPy dtype
  }
  else if (builder_fromiter_iscomplex(obj)) {
    self.complex(obj.cast<std::complex<double>>());
  }
  else if (py::isinstance<py::bytes>(obj)) {
    self.bytestring(obj.cast<std::string>());
  }
  else if (py::isinstance<py::str>(obj)) {
    self.string(obj.cast<std::string>());
  }
  else if (py::isinstance<py::tuple>(obj)) {
    py::tuple tup = obj.cast<py::tuple>();
    self.begintuple(tup.size());
    for (size_t i = 0;  i < tup.size();  i++) {
      self.index((int64_t)i);
      builder_fromiter(self, tup[i]);
    }
    self.endtuple();
  }
  else if (py::isinstance<py::dict>(obj)) {
    py::dict dict = obj.cast<py::dict>();
    self.beginrecord();
    for (auto pair : dict) {
      if (!py::isinstance<py::str>(pair.first)) {
        throw std::invalid_argument(
          std::string("keys of dicts in 'fromiter' must all be strings")
          + FILENAME(__LINE__));
      }
      std::string key = pair.first.cast<std::string>();
      self.field_check(key.c_str());
      builder_fromiter(self, pair.second);
    }
    self.endrecord();
  }
  // np.void is iterable, so it goes before the iterable branch.
  else if (PyObject_TypeCheck(obj.ptr(), builder_fromiter_numpy_void())) {
    py::object names = obj.attr("dtype").attr("names");
    if (names.is_none()) {
      self.bytestring(obj.attr("tolist")().cast<std::string>());
    }
    else {
      self.beginrecord();
      for (auto name : names) {
        std::string key = name.cast<std::string>();
        self.field_check(key.c_str());
        builder_fromiter(self, obj[name]);
      }
      self.endrecord();
    }
  }
  else if (py::isinstance<py::iterable>(obj)) {
    py::iterable seq = obj.cast<py::iterable>();
    self.beginlist();
    for (auto x : seq) {
      builder_fromiter(self, x);
    }
    self.endlist();
  }
  else if (py::isinstance(obj, py::module::import("numpy").attr("datetime64"))) {
    builder_datetime(self, obj);
  }
  else if (py::isinstance(obj, py::module::import("numpy").attr("timedelta64"))) {
    builder_timedelta(self, obj);
  }
  else if (py::isinstance(obj, py::module::import("datetime").attr("datetime"))) {
    builder_datetime(self, obj);
  }
  else if (py::isinstance(obj, py::module::import("datetime").attr("date"))) {
    builder_datetime(self, obj);
  }
  else if (py::isinstance(obj, py::module::import("datetime").attr("time"))) {
    builder_datetime(self, obj);
  }
  else if (py::isinstance(obj, py::module::import("datetime").attr("timedelta"))) {
    builder_timedelta(self, obj);
  }
  else if (py::isinstance(obj, py::module::import("numpy").attr("bool_"))) {
    self.boolean(obj.cast<bool>());
  }
  else if (py::isinstance(obj, py::module::import("numpy").attr("integer"))  ||
           py::isinstance(obj, py::module::import("numpy").attr("floating"))) {
    builder_fromiter_number(self, obj);
  }
  else if (py::isinstance(obj, py::module::import("numpy").attr("complexfloating"))) {
    self.complex(obj.cast<std::complex<double>>());
  }
  // tolist() of a 0-d array drops the datetime/timedelta unit and structured field names.
  else if (py::type::of(obj).is(py::module::import("numpy").attr("ndarray"))
           && obj.attr("ndim").cast<int64_t>() == 0) {
    builder_fromiter(self, obj[py::tuple()]);
  }
  else if (py::hasattr(obj, "to_list")) {
    builder_fromiter(self, obj.attr("to_list")());
  }
  else if (py::hasattr(obj, "tolist")) {
    builder_fromiter(self, obj.attr("tolist")());
  }
  else {

    throw std::invalid_argument(
      std::string("cannot convert ")
      + obj.attr("__repr__")().cast<std::string>() + std::string(" (type ")
      + obj.attr("__class__").attr("__name__").cast<std::string>()
      + std::string(") to an array element") + FILENAME(__LINE__));
  }
}

py::class_<ak::ArrayBuilder>
make_ArrayBuilder(const py::handle& m, const std::string& name) {
  return (py::class_<ak::ArrayBuilder>(m, name.c_str())
      .def(py::init([](const int64_t initial, double resize) -> ak::ArrayBuilder {
        return ak::ArrayBuilder({initial, resize});
      }), py::arg("initial") = 1024, py::arg("resize") = 8)
      .def_property_readonly("_ptr",
                             [](const ak::ArrayBuilder* self) -> size_t {
        return reinterpret_cast<size_t>(self);
      })
      .def("__len__", &ak::ArrayBuilder::length)
      .def("clear", &ak::ArrayBuilder::clear)
      .def("form", [](const ak::ArrayBuilder& self) -> py::object {
        ::EmptyBuffersContainer container;
        int64_t form_key_id = 0;
        return py::str(self.to_buffers(container, form_key_id));
      })
      .def("to_buffers", [](const ak::ArrayBuilder& self) -> py::object {
        ::NumpyBuffersContainer container;
        int64_t form_key_id = 0;
        std::string form = self.to_buffers(container, form_key_id);
        py::tuple out(3);
        out[0] = py::str(form);
        out[1] = py::int_(self.length());
        out[2] = container.container();
        return out;
      })
      .def("null", &ak::ArrayBuilder::null)
      .def("boolean", &ak::ArrayBuilder::boolean)
      .def("integer", &ak::ArrayBuilder::integer)
      .def("real", &ak::ArrayBuilder::real)
      .def("complex", &ak::ArrayBuilder::complex)
      .def("datetime", &builder_datetime)
      .def("timedelta", &builder_timedelta)
      .def("bytestring",
           [](ak::ArrayBuilder& self, const py::bytes& x) -> void {
        self.bytestring(x.cast<std::string>());
      })
      .def("string", [](ak::ArrayBuilder& self, const py::str& x) -> void {
        self.string(x.cast<std::string>());
      })
      .def("beginlist", &ak::ArrayBuilder::beginlist)
      .def("endlist", &ak::ArrayBuilder::endlist)
      .def("begintuple", &ak::ArrayBuilder::begintuple)
      .def("index", &ak::ArrayBuilder::index)
      .def("endtuple", &ak::ArrayBuilder::endtuple)
      .def("beginrecord",
           [](ak::ArrayBuilder& self, const py::object& name) -> void {
        if (name.is(py::none())) {
          self.beginrecord();
        }
        else {
          std::string cppname = name.cast<std::string>();
          self.beginrecord_check(cppname.c_str());
        }
      }, py::arg("name") = py::none())
      .def("field", [](ak::ArrayBuilder& self, const std::string& x) -> void {
        self.field_check(x);
      })
      .def("endrecord", &ak::ArrayBuilder::endrecord)
      .def("fromiter", &builder_fromiter)
  );
}
