#pragma once

#include <map>
#include <ostream>
#include <source_location>
#include <string_view>
#include <string>
#include <vector>

namespace MereTDD {
    class ConfirmException {
    public:
        ConfirmException(unsigned line) : mLine{ line } {}
        virtual ~ConfirmException() = default;

        std::string_view reason() const {
            return mReason;
        }

        unsigned line() const {
            return mLine;
        }

    protected:
        std::string mReason;
        unsigned mLine;
    };

    class BoolConfirmException : public ConfirmException {
    public:
        BoolConfirmException(bool expected, unsigned line) : ConfirmException{ line } {
            mReason += "    Expected: ";
            mReason += expected ? "true" : "false";
        }
    };

    class ActualConfirmException : public ConfirmException {
    public:
        ActualConfirmException(
            std::string_view expected,
            std::string_view actual,
            unsigned line)
            :
            ConfirmException{ line },
            mExpected{ expected },
            mActual{ actual }
        {
            formatReason();
        }

    private:
        void formatReason() {
            mReason += "    Expected: " + mExpected + "\n";
            mReason += "    Actual: " + mActual;
        }

        std::string mExpected;
        std::string mActual;
        int mLine;
    };

    class MissingException {
    public:
        MissingException(std::string_view exType) : mExType{ exType } { }
        std::string_view exType() const {
            return mExType;
        }

    private:
        std::string mExType;
    };

    inline void confirm(
        bool expected,
        bool actual,
        const std::source_location location = std::source_location::current()
    ) {
        if (actual != expected) {
            throw BoolConfirmException(expected, location.line());
        }
    }
    inline void confirm(
        std::string_view expected,
        std::string_view actual,
        const std::source_location location = std::source_location::current()
    ) {
        if (actual != expected) {
            throw ActualConfirmException{
                expected,
                actual,
                location.line()
            };
        }
    }
    inline void confirm(
        const std::string& expected,
        const std::string& actual,
        const std::source_location location = std::source_location::current()
    ) {
        confirm(
            std::string_view(expected),
            std::string_view(actual),
            location
        );
    }
    inline void confirm(
        float expected,
        float actual,
        const std::source_location location = std::source_location::current()
    ) {
        constexpr float epsilon = 1.E-4f;
        if (actual < (expected - epsilon) ||
            actual > (expected + epsilon))
        {
            throw ActualConfirmException(
                std::to_string(expected),
                std::to_string(actual),
                location.line()
            );
        }
    }
    inline void confirm(
        double expected,
        double actual,
        const std::source_location location = std::source_location::current()
    ) {
        constexpr double epsilon = 1.E-6;
        if (actual < (expected - epsilon) ||
            actual > (expected + epsilon))
        {
            throw ActualConfirmException(
                std::to_string(expected),
                std::to_string(actual),
                location.line()
            );
        }
    }
    inline void confirm(
        long double expected,
        long double actual,
        const std::source_location location = std::source_location::current()
    ) {
        constexpr long double epsilon = 1.E-7;
        if (actual < (expected - epsilon) ||
            actual > (expected + epsilon))
        {
            throw ActualConfirmException(
                std::to_string(expected),
                std::to_string(actual),
                location.line()
            );
        }
    }
    template<typename T>
    void confirm(
        const T& expected,
        const T& actual,
        const std::source_location location = std::source_location::current()
    ) {
        if (actual != expected) {
            throw ActualConfirmException(
                std::to_string(expected),
                std::to_string(actual),
                location.line());
        }
    }

    class Test;
    class TestSuite;

    inline std::map<std::string, std::vector<Test*>>& getTests() {
        static std::map<std::string, std::vector<Test*>> tests;
        return tests;
    }

    inline std::map<std::string, std::vector<TestSuite*>>& getTestSuites() {
        static std::map<std::string, std::vector<TestSuite*>> suites;
        return suites;
    }

    inline void addTest(std::string_view suiteName, Test* test) {
        std::string name{ suiteName };
        auto& tests = getTests();
        if (false == tests.contains(name)) {
            tests.try_emplace(name, std::vector<Test*>{});
        }
        tests[name].push_back(test);
    }

    inline void addTestSuite(std::string_view suiteName, TestSuite* suite) {
        std::string name{ suiteName };
        auto& testSuites = getTestSuites();
        if (false == testSuites.contains(name)) {
            testSuites.try_emplace(name, std::vector<TestSuite*>{});
        }
        testSuites[name].push_back(suite);
    }

    class TestBase {
    public:
        TestBase(std::string_view name, std::string_view suiteName)
            : mName{ name }
            , mSuiteName{ suiteName }
            , mPassed{ true }
            , mConfirmLocation{ -1 }
        {
        }

        virtual ~TestBase() = default;

        std::string_view name() const {
            return mName;
        }

        std::string_view suiteName() const {
            return mSuiteName;
        }

        bool passed() const {
            return mPassed;
        }

        std::string_view reason() const {
            return mReason;
        }

        int confirmLocation() const {
            return mConfirmLocation;
        }

        void setFailed(std::string_view reason, int confirmLocation = -1) {
            mPassed = false;
            mReason = reason;
            mConfirmLocation = confirmLocation;
        }

    private:
        std::string mName;
        std::string mSuiteName;
        bool mPassed;
        std::string mReason;
        int mConfirmLocation;
    };

    class Test : public TestBase {
    public:
        Test(std::string_view name, std::string_view suiteName)
            : TestBase{ name, suiteName }
        {
            addTest(suiteName, this);
        }

        virtual void runEx() {
            run();
        }

        virtual void run() = 0;

        std::string_view expectedReason() const {
            return mExpectedReason;
        }

        void setExpectedFailureReason(std::string_view reason) {
            mExpectedReason = reason;
        }

    private:
        std::string mExpectedReason;
    };

    template<typename ExceptionT>
    class TestEx : public Test {
    public:
        TestEx(std::string_view name, std::string_view suiteName, std::string_view exceptionName)
            : Test{ name, suiteName }
            , mExceptionName{ exceptionName }
        {
        }

        void runEx() override {
            try {
                run();
            }
            catch (const ExceptionT&) {
                return;
            }

            throw MissingException(mExceptionName);
        }

    private:
        std::string mExceptionName;
    };

    class TestSuite : public TestBase {
    public:
        TestSuite(std::string_view name, std::string_view suiteName)
            : TestBase{ name, suiteName }
        {
            addTestSuite(suiteName, this);
        }

        virtual void suiteSetup() = 0;

        virtual void suiteTeardown() = 0;
    };

    inline void runTest(
        std::ostream& output,
        Test* test,
        int& numPassed,
        int& numFailed,
        int& numMissedFailed
    )
    {
        output << "------------------ Test: "
            << test->name()
            << std::endl;

        try {
            test->runEx();
        }
        catch (const ConfirmException& ex) {
            test->setFailed(ex.reason(), ex.line());
        }
        catch (const MissingException& ex) {
            std::string message = "Expected exception type ";
            message += ex.exType();
            message += " was not thrown.";
            test->setFailed(message);
        }
        catch(const std::exception& ex) {
            test->setFailed(std::string("Unexpected exception thrown: ") + ex.what());
        }
        catch (...) {
            test->setFailed("Unexpected exception thrown.");
        }

        if (test->passed()) {
            if (!test->expectedReason().empty()) {
                // This test passed but it was supposed to have failed.
                ++numMissedFailed;
                output << "Missed expected failure\n"
                    << "Test passed but was expected to fail."
                    << std::endl;
            }
            else {
                ++numPassed;
                output << "Passed" << std::endl;
            }
        }
        else if (!test->expectedReason().empty() && test->expectedReason() == test->reason()) {
            ++numPassed;
            output << "Expected failure\n"
                << test->reason()
                << std::endl;
        }
        else {
            ++numFailed;
            if (test->confirmLocation() != -1) {
                output << "Failed confirm on line " << test->confirmLocation() << "\n";
            }
            else {
                output << "Failed\n";
            }
            output << test->reason() << std::endl;
        }
    }

    inline bool runSuite(
        std::ostream& output,
        bool setup,
        const std::string& name,
        int& numPassed,
        int& numFailed
    )
    {
        for (auto& suite : getTestSuites()[name]) {
            if (setup) {
                output << "------- Setup: ";
            }
            else {
                output << "------- Teardown: ";
            }
            output << suite->name() << std::endl;

            try {
                if (setup) {
                    suite->suiteSetup();
                }
                else {
                    suite->suiteTeardown();
                }
            }
            catch (ConfirmException const & ex)
            {
                suite->setFailed(ex.reason(), ex.line());
            }
            catch (...)
            {
                suite->setFailed("Unexpected exception thrown.");
            }

            if (suite->passed()) {
                ++numPassed;
                output << "Passed" << std::endl;
            }
            else {
                ++numFailed;
                if (suite->confirmLocation() != -1) {
                    output << "Failed confirm on line " << suite->confirmLocation() << "\n";
                }
                else {
                    output << "Failed\n";
                }
                output << suite->reason() << std::endl;
                return false;
            }
        }

        return true;
    }

    inline int runTests(std::ostream& output) {
        output << "Running "
            << getTests().size()
            << " test suites\n";

        int numPassed = 0;
        int numMissedFailed = 0;
        int numFailed = 0;
        for (const auto& [key, value] : MereTDD::getTests()) {
            std::string suiteDisplayName = "Suite: ";
            if (key.empty()) {
                suiteDisplayName += "Single Tests";
            }
            else {
                suiteDisplayName += key;
            }
            output << "--------------- " << suiteDisplayName << std::endl;

            if (false == key.empty()) {
                if (false == getTestSuites().contains(key)) {
                    output << "Test suite is not found."
                        << " Exiting test application."
                        << std::endl;
                    return ++numFailed;
                }

                if (false == runSuite(output, true, key, numPassed, numFailed)) {
                    output << "Test suite setup failed."
                        << " Skipping tests in suite."
                        << std::endl;
                    continue;
                }
            }

            for (auto* test : value) {
                runTest(output, test, numPassed, numFailed, numMissedFailed);
            }

            if (false == key.empty()) {
                if (false == runSuite(output, false, key, numPassed, numFailed)) {
                    output << "Test suite teardown failed." << std::endl;
                }
            }

        }

        output << "-----------------------------------\n";
        output << "Tests passed: " << numPassed
            << "\nTests failed: " << numFailed;
        if (numMissedFailed != 0) {
            output << "\nTests failures missed: " << numMissedFailed;
        }
        output << std::endl;

        return numFailed;
    }


    template<typename T>
    class SetupAndTeardown : public T {
    public:
        SetupAndTeardown<T>() {
            T::setup();
        }
        ~SetupAndTeardown<T>() {
            T::teardown();
        }
    };

    template<typename T>
    class TestSuiteSetupAndTeardown : public T, public TestSuite {
    public:
        TestSuiteSetupAndTeardown(std::string_view name, std::string_view suite)
            : TestSuite{ name, suite }
        {
        }

        void suiteSetup() override {
            T::setup();
        }

        void suiteTeardown() override {
            T::teardown();
        }
    };
}

#define MERETDD_CLASS_FINAL( line ) Test ## line
#define MERETDD_CLASS_RELAY( line ) MERETDD_CLASS_FINAL( line )
#define MERETDD_CLASS MERETDD_CLASS_RELAY( __LINE__ )

#define MERETDD_INSTANCE_FINAL( line ) test ## line
#define MERETDD_INSTANCE_RELAY( line ) MERETDD_INSTANCE_FINAL( line )
#define MERETDD_INSTANCE MERETDD_INSTANCE_RELAY( __LINE__ )

#define TEST( testName ) \
namespace { \
class MERETDD_CLASS : public MereTDD::Test \
{ \
public: \
    MERETDD_CLASS (std::string_view name) \
    : Test(name, "") \
    { } \
    void run () override; \
}; \
} /* end of unnamed namespace */ \
MERETDD_CLASS MERETDD_INSTANCE(testName); \
void MERETDD_CLASS::run ()

#define TEST_EX( testName, exceptionType ) \
namespace { \
class MERETDD_CLASS : public MereTDD::TestEx<exceptionType> \
{ \
public: \
    MERETDD_CLASS (std::string_view name, \
        std::string_view exceptionName) \
    : TestEx(name, "", exceptionName) \
    { } \
    void run () override; \
}; \
} /* end of unnamed namespace */ \
MERETDD_CLASS MERETDD_INSTANCE(testName, #exceptionType); \
void MERETDD_CLASS::run ()

#define TEST_SUITE( testName, suiteName ) \
namespace { \
class MERETDD_CLASS : public MereTDD::Test \
{ \
public: \
    MERETDD_CLASS (std::string_view name, \
      std::string_view suite) \
    : Test(name, suite) \
    { } \
    void run () override; \
}; \
} /* end of unnamed namespace */ \
MERETDD_CLASS MERETDD_INSTANCE(testName, suiteName); \
void MERETDD_CLASS::run ()


#define TEST_SUITE_EX( testName, suiteName, exceptionType ) \
namespace { \
class MERETDD_CLASS : public MereTDD::TestEx<exceptionType> \
{ \
public: \
    MERETDD_CLASS (std::string_view name, \
        std::string_view suite, \
        std::string_view exceptionName) \
    : TestEx(name, suite, exceptionName) \
    { } \
    void run () override; \
}; \
} /* end of unnamed namespace */ \
MERETDD_CLASS MERETDD_INSTANCE(testName, suiteName, #exceptionType); \
void MERETDD_CLASS::run ()

#define CONFIRM_FALSE(actual) \
    MereTDD::confirm(false, actual)
#define CONFIRM_TRUE(actual) \
    MereTDD::confirm(true, actual)
#define CONFIRM(expected, actual) \
    MereTDD::confirm(expected, actual)