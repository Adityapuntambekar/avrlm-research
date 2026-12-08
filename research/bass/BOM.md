# BASS prototype — parts list (one node + one gateway)

Prices are rough Indian retail ranges (Robu.in / Robocraze / Amazon.in / ElectronicsComp) as of late 2026 — check before buying. The paper chat could not verify live prices.

## Node
| Part | Purpose | Qty | Approx ₹ |
|---|---|---|---|
| ESP32-S3 dev board (N8R8 / N16R8, e.g. ESP32-S3-DevKitC-1 or Seeed XIAO ESP32S3) | MCU, runs features + SNN | 1 | 700–1,500 |
| INMP441 I2S MEMS microphone | Audio | 1 (+1 spare) | 200–350 |
| ADXL362 breakout | Seismic / motion wake (µA-level) | 1 | 700–1,500 |
| SX1262 LoRa module, 865–867 MHz (India ISM band — **not 433 MHz**, see note) e.g. Waveshare Core1262-HF / Ebyte E22-900M | Radio | 1 | 900–1,800 |
| 868 MHz antenna (u.FL/SMA) | Radio | 1 | 150–300 |
| INA219 breakout | Current/power logging | 1 | 150–300 |
| LiPo 3.7 V 2000 mAh + TP4056 charger, or 2×AA lithium holder | Power | 1 | 300–600 |
| Copper tape (Lungfish pads), thin wire loop (umbilical check) | Physical watchdog | — | 100 |
| IP65 junction box, foam, cable glands | Enclosure | 1 | 200–400 |

## Gateway
| Part | Purpose | Qty | Approx ₹ |
|---|---|---|---|
| Heltec WiFi LoRa 32 V3 (ESP32-S3 + SX1262 + OLED, 868 MHz) | Gateway (one board) | 1 | 1,800–2,800 |

## Shared tools
Breadboard + jumpers (₹200), USB-C cables, Bluetooth speaker for playback tests, phone SPL-meter app.
Optional but excellent: **Nordic Power Profiler Kit II** (~₹9–10k) for µA-accurate sleep/inference energy — makes C4 much stronger.

**Total ≈ ₹5,000–8,500** without PPK2.

## Wiring (ESP32-S3 node; adjust pins to your board's pinout)
| Signal | Device pin | ESP32-S3 GPIO (example) |
|---|---|---|
| I2S SCK / WS / SD | INMP441 SCK / WS / SD (L/R → GND) | 4 / 5 / 6 |
| SPI SCK / MOSI / MISO | SX1262 + ADXL362 shared bus | 12 / 11 / 13 |
| CS LoRa / CS ADXL362 | NSS / CS | 10 / 9 |
| LoRa BUSY / DIO1 / RST | SX1262 | 14 / 15 / 16 |
| ADXL362 INT1 (wake) | INT1 | 7 (RTC-capable, for deep-sleep wake) |
| I2C SDA / SCL | INA219 | 8 / 18 |
| Lungfish pads | pad A → GPIO 1 (ADC), pad B → GND, 1 MΩ pull-up | 1 |
| Umbilical loop | loop wire GPIO 2 → GND through the cable, internal pull-up | 2 |

**Radio band note:** the original paper used 433 MHz. LoRaWAN's regional plan for India (IN865) uses **865–867 MHz**, and most LoRa modules and gateways sold in India target that band. Any 433 MHz allowance in India is for very low-power short-range devices. Check the current WPC rules before field use, and say in the paper which band and transmit power you used.
