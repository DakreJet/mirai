// V <l_rpm> <r_rpm>   closed loop speed
// P <l_pwm> <r_pwm>   open loop
// S                   stop
// Z                   zero ticks, clear faults
// D <ms>
// E
// T <ticks_l> <ticks_r> <rpm_l> <rpm_r> <pwm_l> <pwm_r> <flags> <gyro_dps> <heading_deg>
// # <text>
// flags: 1 L stalled, 2 R stalled, 4 braking, 8 deadman,
//        16 L hall-dir fault, 32 R hall-dir fault, 64 L stall fault, 128 R stall fault,
//        256 gyro ok, 512 L overspeed fault, 1024 R overspeed fault
#define USE_GYRO         1

#include <Arduino.h>
#include <stdlib.h>
#include <math.h>
#if USE_GYRO
#include <Wire.h>
#endif

#define COUNTS_PER_REV   90.0f
#define WHEEL_DIAMETER_M 0.165f
#define TRACK_WIDTH_M    0.435f

#define FF_GAIN          0.28f
#define PWM_START        0.0f
#define SPEED_KP         0.30f
#define SPEED_KI         1.50f
#define I_LIMIT          120.0f

#define HEAD_KP          2.0f
#define HEAD_KD          0.35f
#define HEAD_MAX_RPM     70.0f
#define TRIM_FRAC        0.25f

#define GYRO_SIGN        (+1)

#define SYNC_KP          0.8f
#define SYNC_BLEED_S     2.0f

#define DIR_L_FORWARD    HIGH
#define DIR_R_FORWARD    LOW
#define HALL_L_SIGN      (-1)
#define HALL_R_SIGN      (+1)
#define AUTO_HALL_FLIP   0

#define MAX_RPM          150.0f
#define ACCEL_RPM_S      300.0f
#define STOP_RPM_S       800.0f
#define DEADMAN_MS       1000UL
#define BRAKE_HOLD_MS    1000UL

#define KICK_PWM         200
#define KICK_MS          80UL
#define KICK_WAIT_MS     150UL
#define KICK_COOLDOWN_MS 400UL
#define KICK_HOLD_PWM    90
#define PIVOT_HOLD_FULL_RPM 15.0f
#define PIVOT_OVER_RPM   10.0f
#define PARTNER_HOLD_RPM 8.0f

#define PWM_L_PIN     9
#define DIR_L_PIN     7
#define BRK_L_PIN     4
#define SPD_L_PIN     2

#define PWM_R_PIN     11
#define DIR_R_PIN     6
#define BRK_R_PIN     5
#define SPD_R_PIN     3

#define PWM_CEIL         255
#define CONTROL_MS       20UL
#define TELEM_MS         50UL
#define STATUS_MS        500UL
#define STALL_US         150000UL
#define REVERSE_OK_RPM   15.0f
#define WRONG_DIR_RPM    20.0f
#define WRONG_DIR_MS     250UL
#define WRONG_DIR_FRAC   0.5f
#define STALL_CUT_MS     2000UL
#define STALL_CUT_PWM    120
#define OVERSPEED_RPM    50.0f
#define OVERSPEED_PWM    50.0f
#define OVERSPEED_MS     600UL
#define FAULT_RETRY_MS   1500UL
#define FAULT_RETRY_MAX  3

#define PI_F             3.14159265f
#define RAD2DEG          57.29578f

#define MPU_ADDR         0x68
#define GYRO_LSB         131.0f
#define BIAS_SAMPLES     400
#define BIAS_TAU_S       20.0f
#define GYRO_SETTLE_MS   1000
#define BIAS_STILL_US    1000000UL
#define BIAS_GATE_DPS    3.0f

enum { FAULT_NONE = 0, FAULT_HALL_DIR = 1, FAULT_STALL = 2, FAULT_OVERSPEED = 3 };

struct Motor {
    uint8_t pwmPin, dirPin, brkPin, fwdLevel;
    int8_t  hallSign;

    volatile int32_t  ticks;
    volatile uint32_t lastEdgeUs;
    volatile uint8_t  hallState;
    volatile uint16_t hallErrors;
    volatile uint32_t sPulses;

    int32_t  prevTicks;
    uint32_t prevEdgeUs;
    float    target, ramped, measured, integ;
    int      pwm;
    int8_t   dirOut;
    bool     stalled, stopped, brakeOn;
    uint32_t brakeUntilMs, wrongSinceMs, stallSinceMs, overSinceMs;
    uint8_t  fault;

    uint32_t moveSinceMs;
    uint32_t kickUntilMs, kickReadyMs;
    int32_t  kickTicks;
    bool     kicking;
    uint8_t  hallFlips;
};

Motor ML, MR;

bool     rawMode = false, deadman = false;
uint32_t deadmanMs = DEADMAN_MS;
uint32_t lastControlMs = 0, lastTelemMs = 0, lastCmdMs = 0, lastStatusMs = 0;
char     buf[48];
uint8_t  bufLen = 0;

uint32_t faultSinceMs = 0;
uint8_t  faultTries   = 0;

bool  gyroOk      = false;
float gyroBias    = 0.0f;
float heading     = 0.0f;
float headTarget  = 0.0f;
float headErrPrev = 0.0f;
float headTrim    = 0.0f;
float syncRef     = 0.0f;
float gyroRate    = 0.0f;

void handle(char *s);
void printState();

static const int8_t HALL_POS[8] = { -1, 0, 2, 1, 4, 5, 3, -1 };

static inline uint8_t hallL(uint8_t pc) { return pc & 0x07; }

#if USE_GYRO
static inline uint8_t hallR(uint8_t pb) {
    return ((pb & 0x01) << 2) | (((pb >> 2) & 1) << 1) | ((pb >> 4) & 1);
}
#else
static inline uint8_t hallR(uint8_t pc) {
    return (((pc >> 3) & 1) << 2) | (((pc >> 4) & 1) << 1) | ((pc >> 5) & 1);
}
#endif

static inline void hallEdge(Motor &m, uint8_t s, uint32_t nowUs) {
    if (s == m.hallState) return;
    int8_t b = HALL_POS[s];
    if (b < 0) { m.hallErrors++; return; }
    int8_t a = m.hallState ? HALL_POS[m.hallState] : -1;
    m.hallState = s;
    if (a < 0) return;
    int8_t d = b - a;
    if (d < 0) d += 6;
    int8_t step;
    if      (d == 1) step =  1;
    else if (d == 5) step = -1;
    else if (d == 2) step =  2;
    else if (d == 4) step = -2;
    else { m.hallErrors++; return; }
    m.ticks += step * m.hallSign;
    m.lastEdgeUs = nowUs;
}

#if USE_GYRO
ISR(PCINT1_vect) { hallEdge(ML, hallL(PINC), micros()); }
ISR(PCINT0_vect) { hallEdge(MR, hallR(PINB), micros()); }
#else
ISR(PCINT1_vect) {
    uint8_t  p   = PINC;
    uint32_t now = micros();
    hallEdge(ML, hallL(p), now);
    hallEdge(MR, hallR(p), now);
}
#endif

void isrSpeedL() { ML.sPulses++; }
void isrSpeedR() { MR.sPulses++; }

#if USE_GYRO
void mpuWrite(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(reg);
    Wire.write(val);
    Wire.endTransmission();
}

bool mpuBegin() {
    Wire.begin();
    Wire.setClock(400000);

    Wire.beginTransmission(MPU_ADDR);
    if (Wire.endTransmission() != 0) return false;

    mpuWrite(0x6B, 0x01);
    delay(50);
    mpuWrite(0x1B, 0x00);
    mpuWrite(0x1A, 0x03);
    delay(50);
    return true;
}

int16_t mpuRawZ() {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x47);
    Wire.endTransmission(false);
    Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)2);
    if (Wire.available() < 2) return 0;
    int16_t hi = Wire.read();
    int16_t lo = Wire.read();
    return (int16_t)((hi << 8) | (lo & 0xFF));
}

void mpuCalibrate() {
    if (!gyroOk) return;
    Serial.println(F("# hold still"));
    for (uint16_t i = 0; i < GYRO_SETTLE_MS / 5; i++) { mpuRawZ(); delay(5); }
    float sum = 0.0f;
    for (uint16_t i = 0; i < BIAS_SAMPLES; i++) {
        sum += (float)mpuRawZ();
        delay(3);
    }
    gyroBias    = sum / BIAS_SAMPLES;
    heading     = 0.0f;
    headTarget  = 0.0f;
    headErrPrev = 0.0f;
    Serial.print(F("# gyro bias "));
    Serial.print(gyroBias, 1);
    Serial.print(F(" LSB = "));
    Serial.print(gyroBias / GYRO_LSB, 2);
    Serial.println(F(" deg/s"));
}
#endif

void measureSpeed(Motor &m, uint32_t nowUs) {
    int32_t  t;
    uint32_t e;
    noInterrupts(); t = m.ticks; e = m.lastEdgeUs; interrupts();

    int32_t  d     = t - m.prevTicks;
    uint32_t since = nowUs - e;
    m.stalled = since > STALL_US;

    float rpm;
    if (d != 0) {
        uint32_t span = e - m.prevEdgeUs;
        if (span > STALL_US) span = STALL_US;
        if (span < 200UL)    span = 200UL;
        rpm = ((float)d / COUNTS_PER_REV) * 60.0e6f / (float)span;
        m.prevTicks  = t;
        m.prevEdgeUs = e;
    } else if (m.stalled) {
        rpm = 0.0f;
    } else {
        if (since < 200UL) since = 200UL;
        float cap = 60.0e6f / (COUNTS_PER_REV * (float)since);
        rpm = m.measured;
        if (rpm >  cap) rpm =  cap;
        if (rpm < -cap) rpm = -cap;
    }
    m.measured = (rpm == 0.0f) ? 0.0f : 0.6f * rpm + 0.4f * m.measured;
    if (fabs(m.measured) < 0.5f) m.measured = 0.0f;
}

void setDir(Motor &m, int8_t d) {
    if (d == m.dirOut) return;
    digitalWrite(m.dirPin, d > 0 ? m.fwdLevel : !m.fwdLevel);
    m.dirOut = d;
    m.integ  = 0.0f;
}

void setBrake(Motor &m, bool on) {
    if (on == m.brakeOn) return;
    digitalWrite(m.brkPin, on ? HIGH : LOW);
    m.brakeOn = on;
}

void setPwm(Motor &m, int duty) {
    if (duty < 0)        duty = 0;
    if (duty > PWM_CEIL) duty = PWM_CEIL;
    analogWrite(m.pwmPin, duty);
    m.pwm = duty * m.dirOut;
}

void driveWheel(Motor &m, float dt, uint32_t nowMs, bool halt, float trimRpm) {
    float goal = halt ? 0.0f : m.target;
    if (halt) m.ramped = 0.0f;

    float step = (deadman ? STOP_RPM_S : ACCEL_RPM_S) * dt;
    float e = goal - m.ramped;
    if (e >  step) e =  step;
    if (e < -step) e = -step;
    m.ramped += e;

    bool waitReverse = false;
    if (m.ramped * m.dirOut < 0.0f) {
        if (fabs(m.measured) > REVERSE_OK_RPM) { m.ramped = 0.0f; waitReverse = true; }
        else setDir(m, m.ramped > 0.0f ? 1 : -1);
    }

    if (m.ramped == 0.0f) {
        m.integ = 0.0f;
        setPwm(m, 0);
        if (!m.stopped) { m.stopped = true; m.brakeUntilMs = nowMs + BRAKE_HOLD_MS; }
        setBrake(m, waitReverse || (int32_t)(m.brakeUntilMs - nowMs) > 0);
        m.wrongSinceMs = m.stallSinceMs = m.moveSinceMs = m.overSinceMs = 0;
        m.kicking = false;
        return;
    }

    if (m.stopped || !m.moveSinceMs) m.moveSinceMs = nowMs | 1;
    m.stopped = false;
    setBrake(m, false);

    float sp = m.ramped + trimRpm;
    if (m.ramped > 0.0f && sp < 0.0f) sp = 0.0f;
    if (m.ramped < 0.0f && sp > 0.0f) sp = 0.0f;

    float want = fabs(sp);
    float have = m.measured * m.dirOut;
    float err  = want - (have > 0.0f ? have : 0.0f);
    float out  = PWM_START + FF_GAIN * want + SPEED_KP * err + m.integ;

    bool ramping     = (m.ramped != goal) && !m.stalled;
    bool pushingHigh = (out >= PWM_CEIL && err > 0.0f);
    bool pushingLow  = (out <= 0.0f     && err < 0.0f);
    if (!ramping && !pushingHigh && !pushingLow) m.integ += SPEED_KI * err * dt;
    float iMin = -0.25f * (PWM_START + FF_GAIN * want);
    if (m.integ > I_LIMIT) m.integ = I_LIMIT;
    if (m.integ < iMin)    m.integ = iMin;

    bool pivot = (ML.ramped * MR.ramped) < 0.0f;
    if (have > want + PIVOT_OVER_RPM && m.integ > 0.0f) {
        m.integ = 0.0f;
        out = PWM_START + FF_GAIN * want + SPEED_KP * err;
    }

    int32_t tnow;
    noInterrupts(); tnow = m.ticks; interrupts();
    if (m.kicking) {
        if (tnow != m.kickTicks || (int32_t)(m.kickUntilMs - nowMs) <= 0) {
            m.kicking     = false;
            m.kickReadyMs = nowMs + KICK_COOLDOWN_MS;
            if (tnow != m.kickTicks && pivot) {
                float scale = want / PIVOT_HOLD_FULL_RPM;
                if (scale > 1.0f) scale = 1.0f;
                float base = out - m.integ;
                float need = (float)KICK_HOLD_PWM * scale - base;
                if (need > I_LIMIT) need = I_LIMIT;
                if (m.integ < need) { m.integ = need; out = base + m.integ; }
            }
        } else if (out < (float)KICK_PWM) {
            out = (float)KICK_PWM;
        }
    } else if (m.stalled && want > 1.0f &&
               (nowMs - m.moveSinceMs) > KICK_WAIT_MS &&
               (int32_t)(m.kickReadyMs - nowMs) <= 0) {
        m.kicking     = true;
        m.kickUntilMs = nowMs + KICK_MS;
        m.kickTicks   = tnow;
        out           = (float)KICK_PWM;
    }

    Motor &p = (&m == &ML) ? MR : ML;
    if (!m.stalled && p.stalled && !p.fault && fabs(p.ramped) >= PARTNER_HOLD_RPM) {
        if (m.integ > 0.0f) m.integ = 0.0f;
        m.kicking = false;
        out = 0.0f;
    }

    setPwm(m, (int)(out + 0.5f));

    bool wrongWay = (have < -WRONG_DIR_RPM) && (out > 40.0f) && (want > 25.0f);
    if (wrongWay) {
        if (!m.wrongSinceMs) m.wrongSinceMs = nowMs | 1;
        else if (nowMs - m.wrongSinceMs > WRONG_DIR_MS) {
            bool looksLikeSign = (have < -WRONG_DIR_FRAC * want);
#if AUTO_HALL_FLIP
            if (looksLikeSign && m.hallFlips < 1) {
                m.hallFlips++;
                noInterrupts();
                m.hallSign = -m.hallSign;
                m.prevTicks = m.ticks;
                interrupts();
                m.measured = 0.0f;
                m.integ    = 0.0f;
                m.wrongSinceMs = 0;
                Serial.print(&m == &ML ? F("# left") : F("# right"));
                Serial.print(F(" hall flipped to "));
                Serial.println((int)m.hallSign);
            } else {
                m.fault = FAULT_HALL_DIR;
            }
#else
            (void)looksLikeSign;
            m.fault = FAULT_HALL_DIR;
#endif
        }
    } else m.wrongSinceMs = 0;

    if (m.stalled && (out >= (float)STALL_CUT_PWM || m.integ >= 0.9f * I_LIMIT)) {
        if (!m.stallSinceMs) m.stallSinceMs = nowMs | 1;
        else if (nowMs - m.stallSinceMs > STALL_CUT_MS) m.fault = FAULT_STALL;
    } else m.stallSinceMs = 0;

    if (fabs(m.measured) > want + OVERSPEED_RPM &&
        out > FF_GAIN * want + OVERSPEED_PWM) {
        if (!m.overSinceMs) m.overSinceMs = nowMs | 1;
        else if (nowMs - m.overSinceMs > OVERSPEED_MS) m.fault = FAULT_OVERSPEED;
    } else m.overSinceMs = 0;
}

void updateHeading(float dt) {
    bool driving = (fabs(ML.ramped) > 0.5f) || (fabs(MR.ramped) > 0.5f);

    bool noAuthority = (ML.stalled && fabs(ML.ramped) > 0.5f) ||
                       (MR.stalled && fabs(MR.ramped) > 0.5f);

#if USE_GYRO
    int16_t raw  = mpuRawZ();
    float   rate = ((float)raw - gyroBias) / GYRO_LSB * (float)GYRO_SIGN;
    gyroRate = gyroOk ? rate : 0.0f;
    heading += rate * dt;

    if (!driving || !gyroOk || noAuthority || ML.fault || MR.fault) {
        headTarget  = heading;
        headErrPrev = 0.0f;
        headTrim    = 0.0f;
        if (!driving && !rawMode && gyroOk) {
            uint32_t eL, eR, nowUs = micros();
            noInterrupts(); eL = ML.lastEdgeUs; eR = MR.lastEdgeUs; interrupts();
            bool wheelsStill = (nowUs - eL) > BIAS_STILL_US && (nowUs - eR) > BIAS_STILL_US;
            if (wheelsStill && fabs(rate) < BIAS_GATE_DPS)
                gyroBias += ((float)raw - gyroBias) * (dt / BIAS_TAU_S);
        }
        return;
    }

    float vL = (ML.ramped / 60.0f) * PI_F * WHEEL_DIAMETER_M;
    float vR = (MR.ramped / 60.0f) * PI_F * WHEEL_DIAMETER_M;
    headTarget += ((vR - vL) / TRACK_WIDTH_M) * RAD2DEG * dt;

    float err = headTarget - heading;
    float d   = (dt > 0.0f) ? (err - headErrPrev) / dt : 0.0f;
    headErrPrev = err;
    headTrim = HEAD_KP * err + HEAD_KD * d;
#else
    int32_t tl, tr;
    noInterrupts(); tl = ML.ticks; tr = MR.ticks; interrupts();
    gyroRate = 0.0f;

    if (!driving || noAuthority || ML.fault || MR.fault) {
        syncRef  = (float)(tl - tr);
        headTrim = 0.0f;
        return;
    }
    syncRef += ((ML.ramped - MR.ramped) / 60.0f) * COUNTS_PER_REV * dt;

    float actual = (float)(tl - tr);
    syncRef += (actual - syncRef) * (dt / SYNC_BLEED_S);
    headTrim = -SYNC_KP * (syncRef - actual);
#endif

    float fastest = fabs(ML.ramped);
    if (fabs(MR.ramped) > fastest) fastest = fabs(MR.ramped);
    float lim = TRIM_FRAC * fastest;
    if (lim > HEAD_MAX_RPM) lim = HEAD_MAX_RPM;

    if (headTrim >  lim) headTrim =  lim;
    if (headTrim < -lim) headTrim = -lim;
}

float clampRpm(float v) {
    if (v >  MAX_RPM) return  MAX_RPM;
    if (v < -MAX_RPM) return -MAX_RPM;
    return v;
}

void rawOut(Motor &m, int v) {
    if (v >  PWM_CEIL) v =  PWM_CEIL;
    if (v < -PWM_CEIL) v = -PWM_CEIL;
    setBrake(m, false);
    if (v != 0) setDir(m, v > 0 ? 1 : -1);
    setPwm(m, abs(v));
}

void handle(char *s) {
    for (char *q = s; *q; q++) if (*q == ',') *q = ' ';
    while (*s == ' ') s++;
    char c = *s;
    if (c >= 'a' && c <= 'z') c -= 32;
    char *p = s + 1;
    uint32_t now = millis();

    if (c == 'V') {
        float l = (float)strtod(p, &p);
        float r = (float)strtod(p, &p);
        if (rawMode) { rawMode = false; ML.ramped = MR.ramped = 0.0f; }
        ML.target = clampRpm(l);
        MR.target = clampRpm(r);
        lastCmdMs = now;
        deadman = false;

    } else if (c == 'P') {
        int l = (int)strtol(p, &p, 10);
        int r = (int)strtol(p, &p, 10);
        rawMode = true;
        ML.target = MR.target = ML.ramped = MR.ramped = 0.0f;
        ML.stopped = MR.stopped = false;
        ML.kicking = MR.kicking = false;
        headTrim = 0.0f;
        rawOut(ML, l);
        rawOut(MR, r);
        lastCmdMs = now;
        deadman = false;

    } else if (c == 'S') {
        rawMode = false;
        ML.target = MR.target = ML.ramped = MR.ramped = 0.0f;
        Serial.println(F("# stop"));

    } else if (c == 'Z') {
        noInterrupts();
        ML.ticks = MR.ticks = 0;
        ML.hallErrors = MR.hallErrors = 0;
        ML.sPulses = MR.sPulses = 0;
        interrupts();
        ML.prevTicks = MR.prevTicks = 0;
        ML.fault = MR.fault = FAULT_NONE;
        faultSinceMs = 0; faultTries = 0;
        heading = headTarget = headErrPrev = headTrim = syncRef = 0.0f;
        Serial.println(F("# zeroed"));

    } else if (c == 'D') {
        long ms = strtol(p, &p, 10);
        if (ms < 100)   ms = 100;
        if (ms > 60000) ms = 60000;
        deadmanMs = (uint32_t)ms;
        Serial.print(F("# deadman ")); Serial.print(deadmanMs); Serial.println(F(" ms"));

    } else if (c == 'E' || c == '?') {
        printState();
    }
}

void printState() {
    int32_t tl, tr; uint16_t el, er; uint32_t sl, sr; uint8_t hl, hr;
    noInterrupts();
    tl = ML.ticks; tr = MR.ticks; el = ML.hallErrors; er = MR.hallErrors;
    sl = ML.sPulses; sr = MR.sPulses; hl = ML.hallState; hr = MR.hallState;
    interrupts();

    Serial.println(F("# mirai v4"));
    Serial.print(F("# ticks L "));        Serial.print(tl);
    Serial.print(F("  R "));              Serial.println(tr);
    Serial.print(F("# S pulses L "));     Serial.print(sl);
    Serial.print(F("  R "));              Serial.println(sr);
    Serial.print(F("# hall state L "));   Serial.print(hl);
    Serial.print(F("  R "));              Serial.print(hr);
    Serial.print(F("  errors L "));       Serial.print(el);
    Serial.print(F("  R "));              Serial.println(er);
    Serial.print(F("# hall sign L "));    Serial.print((int)ML.hallSign);
    Serial.print(F("  R "));              Serial.print((int)MR.hallSign);
    Serial.print(F("  flips L "));       Serial.print(ML.hallFlips);
    Serial.print(F(" R "));               Serial.println(MR.hallFlips);
    Serial.print(F("# dir L "));          Serial.print(ML.dirOut);
    Serial.print(F("  R "));              Serial.print(MR.dirOut);
    Serial.print(F("  fault L "));        Serial.print(ML.fault);
    Serial.print(F("  R "));              Serial.print(MR.fault);
    Serial.print(F("  tries "));          Serial.print(faultTries);
    Serial.print(F("  deadman "));        Serial.print(deadmanMs);
    Serial.println(F(" ms"));
#if USE_GYRO
    Serial.print(F("# gyro "));
    if (gyroOk) {
        Serial.print(F("OK  bias "));     Serial.print(gyroBias, 1);
        Serial.print(F(" LSB  head "));   Serial.print(heading, 1);
        Serial.print(F(" deg  err "));    Serial.print(headTarget - heading, 1);
        Serial.print(F(" deg  trim "));   Serial.print(headTrim, 1);
        Serial.println(F(" rpm"));
    } else {
        Serial.println(F("dead"));
    }
#else
    Serial.print(F("# no gyro build, ref "));
    Serial.print(syncRef, 0);
    Serial.print(F("  trim "));           Serial.print(headTrim, 1);
    Serial.println(F(" rpm"));
#endif
    Serial.println(F("# cmds: V l r | P l r | S | Z | D ms | E"));
}

void initMotor(Motor &m, uint8_t pwmPin, uint8_t dirPin, uint8_t brkPin,
               uint8_t fwdLevel, int8_t hallSign, uint8_t hallNow) {
    m.pwmPin = pwmPin; m.dirPin = dirPin; m.brkPin = brkPin;
    m.fwdLevel = fwdLevel; m.hallSign = hallSign;
    pinMode(pwmPin, OUTPUT); pinMode(dirPin, OUTPUT); pinMode(brkPin, OUTPUT);
    analogWrite(pwmPin, 0);
    digitalWrite(brkPin, LOW);   m.brakeOn = false;
    digitalWrite(dirPin, fwdLevel); m.dirOut = 1;
    m.stopped   = true;
    m.hallState = (HALL_POS[hallNow] >= 0) ? hallNow : 0;
    m.lastEdgeUs = m.prevEdgeUs = micros();
    m.kicking = false;
    m.kickUntilMs = m.kickReadyMs = m.moveSinceMs = 0; m.kickTicks = 0;
    m.hallFlips = 0;
}

void setup() {
    Serial.begin(115200);

    pinMode(A0, INPUT_PULLUP);
    pinMode(A1, INPUT_PULLUP);
    pinMode(A2, INPUT_PULLUP);
#if USE_GYRO
    pinMode(8,  INPUT_PULLUP);
    pinMode(10, INPUT_PULLUP);
    pinMode(12, INPUT_PULLUP);
#else
    pinMode(A3, INPUT_PULLUP);
    pinMode(A4, INPUT_PULLUP);
    pinMode(A5, INPUT_PULLUP);
#endif
    pinMode(SPD_L_PIN, INPUT_PULLUP);
    pinMode(SPD_R_PIN, INPUT_PULLUP);

    initMotor(ML, PWM_L_PIN, DIR_L_PIN, BRK_L_PIN, DIR_L_FORWARD, HALL_L_SIGN,
              hallL(PINC));
#if USE_GYRO
    initMotor(MR, PWM_R_PIN, DIR_R_PIN, BRK_R_PIN, DIR_R_FORWARD, HALL_R_SIGN,
              hallR(PINB));
    PCICR  |= _BV(PCIE1);  PCMSK1 |= 0x07;
    PCICR  |= _BV(PCIE0);  PCMSK0 |= 0x15;
#else
    initMotor(MR, PWM_R_PIN, DIR_R_PIN, BRK_R_PIN, DIR_R_FORWARD, HALL_R_SIGN,
              hallR(PINC));
    PCICR  |= _BV(PCIE1);  PCMSK1 |= 0x3F;
#endif
    attachInterrupt(digitalPinToInterrupt(SPD_L_PIN), isrSpeedL, CHANGE);
    attachInterrupt(digitalPinToInterrupt(SPD_R_PIN), isrSpeedR, CHANGE);

#if USE_GYRO
    gyroOk = mpuBegin();
    if (gyroOk) mpuCalibrate();
    else Serial.println(F("# no gyro"));
#endif

    lastControlMs = lastTelemMs = lastCmdMs = lastStatusMs = millis();
    printState();
}

void loop() {
    while (Serial.available() > 0) {
        char ch = (char)Serial.read();
        if (ch == '\n' || ch == '\r') {
            if (bufLen > 0) { buf[bufLen] = '\0'; handle(buf); bufLen = 0; }
        } else if (bufLen < sizeof(buf) - 1) {
            buf[bufLen++] = ch;
        } else {
            bufLen = 0;
        }
    }

    uint32_t now = millis();

    if (!deadman && now - lastCmdMs > deadmanMs) {
        deadman = true;
        ML.target = MR.target = 0.0f;
        if (rawMode) { rawMode = false; ML.ramped = MR.ramped = 0.0f; }
    }

    if (now - lastControlMs >= CONTROL_MS) {
        float dt = (now - lastControlMs) / 1000.0f;
        lastControlMs = now;

        uint32_t us = micros();
        measureSpeed(ML, us);
        measureSpeed(MR, us);

        bool latched = (ML.fault == FAULT_OVERSPEED || MR.fault == FAULT_OVERSPEED);
        if (latched) {
            if (!faultSinceMs) {
                faultSinceMs = now | 1;
                Serial.print(F("# runaway L ")); Serial.print(ML.fault == FAULT_OVERSPEED);
                Serial.print(F(" R "));          Serial.println(MR.fault == FAULT_OVERSPEED);
            }
        } else if (ML.target == 0.0f && MR.target == 0.0f) {
            ML.fault = MR.fault = FAULT_NONE;
            faultSinceMs = 0;
            faultTries   = 0;
        } else if (ML.fault || MR.fault) {
            if (!faultSinceMs) {
                faultSinceMs = now | 1;
                faultTries++;
                Serial.print(F("# fault L ")); Serial.print(ML.fault);
                Serial.print(F(" R "));        Serial.print(MR.fault);
                Serial.print(F("  try "));
                Serial.print(faultTries);      Serial.print('/');
                Serial.println(FAULT_RETRY_MAX);
            } else if (faultTries < FAULT_RETRY_MAX &&
                       now - faultSinceMs > FAULT_RETRY_MS) {
                ML.fault = MR.fault = FAULT_NONE;
                faultSinceMs = 0;
                Serial.println(F("# retrying"));
            }
        }
        bool halt = ML.fault || MR.fault;

        updateHeading(dt);
        if (!rawMode) {
            if (halt) headTrim = 0.0f;
            driveWheel(ML, dt, now, halt, -headTrim);
            driveWheel(MR, dt, now, halt,  headTrim);
        }
    }

    if (now - lastTelemMs >= TELEM_MS) {
        lastTelemMs += TELEM_MS;
        if (now - lastTelemMs > 500UL) lastTelemMs = now;

        int32_t tl, tr;
        noInterrupts(); tl = ML.ticks; tr = MR.ticks; interrupts();

        uint16_t flags = 0;
        if (ML.stalled)                  flags |= 0x01;
        if (MR.stalled)                  flags |= 0x02;
        if (ML.brakeOn || MR.brakeOn)    flags |= 0x04;
        if (deadman)                     flags |= 0x08;
        if (ML.fault == FAULT_HALL_DIR)  flags |= 0x10;
        if (MR.fault == FAULT_HALL_DIR)  flags |= 0x20;
        if (ML.fault == FAULT_STALL)     flags |= 0x40;
        if (MR.fault == FAULT_STALL)     flags |= 0x80;
        if (ML.fault == FAULT_OVERSPEED) flags |= 0x200;
        if (MR.fault == FAULT_OVERSPEED) flags |= 0x400;
#if USE_GYRO
        if (gyroOk)                      flags |= 0x100;
#endif

        Serial.print(F("T "));
        Serial.print(tl);                Serial.print(' ');
        Serial.print(tr);                Serial.print(' ');
        Serial.print(ML.measured, 2);    Serial.print(' ');
        Serial.print(MR.measured, 2);    Serial.print(' ');
        Serial.print(ML.pwm);            Serial.print(' ');
        Serial.print(MR.pwm);            Serial.print(' ');
        Serial.print(flags);             Serial.print(' ');
        Serial.print(gyroRate, 2);       Serial.print(' ');
        Serial.println(heading, 2);
    }

    if (now - lastStatusMs >= STATUS_MS) {
        lastStatusMs = now;
        if (fabs(ML.ramped) > 0.5f || fabs(MR.ramped) > 0.5f) {
            int32_t tl, tr;
            noInterrupts(); tl = ML.ticks; tr = MR.ticks; interrupts();
            Serial.print(F("# L=")); Serial.print(tl);
            Serial.print(F(" R="));  Serial.print(tr);
            Serial.print(F(" rpm ")); Serial.print(ML.measured, 0);
            Serial.print('/');        Serial.print(MR.measured, 0);
#if USE_GYRO
            Serial.print(F(" head ")); Serial.print(heading, 1);
            Serial.print(F(" err "));  Serial.print(headTarget - heading, 1);
#endif
            Serial.print(F(" trim ")); Serial.print(headTrim, 0);
            Serial.print(F(" pwm "));  Serial.print(ML.pwm);
            Serial.print('/');         Serial.print(MR.pwm);
            Serial.print(F(" ["));
            if (ML.stalled) Serial.print(F("L-stall "));
            if (MR.stalled) Serial.print(F("R-stall "));
            if (ML.brakeOn) Serial.print(F("L-brake "));
            if (MR.brakeOn) Serial.print(F("R-brake "));
            if (ML.kicking || MR.kicking) Serial.print(F("kick "));
            Serial.println(']');
        }
    }
}
