/*
 * cellsite-ns3.cc — ส่วน ns-3 ของ cellsite_qopt (โปรแกรมเดียว มี 2 โหมด)
 *
 *   --mode=gain : คำนวณ channel gain จากทุก sector ไปยังทุกจุดทดสอบ ด้วย propagation model ของ ns-3
 *                 (3GPP TR 38.901 UMa / UMi / RMa + channel condition LOS/NLOS + shadowing)
 *                 -> gain.csv  ใช้แทนสูตร 3GPP ใน Python (channel.model = ns3_run)
 *
 *                 + noise.csv (noise ของ UE แบบ LTE ดู --mode=noise) ใช้เป็น N ในเงื่อนไข SINR ของ optimizer
 *
 *   --mode=noise: เขียนเฉพาะ noise.csv — noise power ที่ UE ของโมดูล lte ใช้จริง
 *                 (LteSpectrumValueHelper::CreateNoisePowerSpectralDensity ตัวเดียวกับ LteUePhy, รวมทุก RB)
 *                 ใช้เมื่อ channel.model ไม่ใช่ ns3_run แต่ตั้ง channel.noise.source = ns3
 *
 *   --mode=lte  : จำลองระบบ LTE downlink เต็มรูป (โมดูล lte ของ ns-3: PHY, RRC, scheduler)
 *                 ตั้งกำลังส่งของแต่ละ sector ตาม powers.csv (ผลจาก optimizer) และผูก UE กับ serving sector
 *                 แล้ววัด SINR ที่ UE รายงานจริง -> sinr.csv (+ gain_lte.csv = gain ที่ช่องสัญญาณ LTE ใช้)
 *                 ใช้ตรวจว่าคำตอบของ optimizer ผ่านเงื่อนไข SINR ในการจำลองระดับระบบหรือไม่ (validation.ns3_lte)
 *                 ช่องสัญญาณของ LTE มี 2 แบบ
 *                   (ไม่ใส่ --gainIn) propagation 3GPP ของ ns-3 เอง (--scenario/--condition/--shadowing)
 *                   --gainIn=gain_in.csv  ใช้ gain ชุดเดียวกับที่ optimizer ใช้ (MatrixPropagationLossModel)
 *                                         เช่น ผลจาก --mode=gain ที่มี shadowing/LOS แบบสุ่ม จะได้ realization เดียวกัน
 *
 * ทั้งสองโหมดใช้สายอากาศ sector แบบ 3GPP (CellsiteSectorAntenna ด้านล่าง) ซึ่งเป็นสูตรเดียวกับ
 * qcellopt/channel/analytic.py → antenna_gain_db  จึงเทียบผลกับฝั่ง Python ได้ตรง ๆ
 *
 * ติดตั้ง (Python ทำให้อัตโนมัติเมื่อ channel.ns3.auto_install = true):
 *   mkdir -p <ns3_root>/scratch/cellsite-ns3
 *   cp ns3/cellsite-ns3/cellsite-ns3.cc <ns3_root>/scratch/cellsite-ns3/
 *   cd <ns3_root> && ./ns3 build cellsite-ns3
 *
 * รันเอง:
 *   ./ns3 run --cwd=<dir> "cellsite-ns3 --mode=gain --scenario=UMa --condition=nlos"
 *   ./ns3 run --cwd=<dir> "cellsite-ns3 --mode=lte --powers=powers.csv --nRb=50"
 *
 * ไฟล์อินพุต (ส่งออกโดย qcellopt/ns3/__init__.py)
 *   sites.csv  : sector_id,site_id,x,y,z,azimuth_deg,orientation_deg_ns3,tilt_deg
 *   ues.csv    : ue_id,x,y,z,serving_sector
 *   powers.csv : sector_id,power_dbm                       (เฉพาะ --mode=lte)
 *   gain_in.csv: ue_id,sector_id,gain_db                   (ไม่บังคับ, --mode=lte --gainIn=...)
 * ไฟล์เอาต์พุต
 *   gain.csv / gain_lte.csv : ue_id,sector_id,gain_db,los   (gain_db = antenna gain - path loss [+ shadowing])
 *   noise.csv               : noise_w,noise_dbm,n_rb,noise_figure_db,earfcn,bandwidth_hz
 *   sinr.csv                : ue_id,serving_sector,cell_id,n_samples,sinr_db,sinr_db_min,sinr_db_max,rsrp_dbm
 */
#include "ns3/antenna-module.h"
#include "ns3/core-module.h"
#include "ns3/lte-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/propagation-module.h"
#include "ns3/spectrum-module.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("CellsiteNs3");

// =====================================================================================
// สายอากาศ sector แบบ 3GPP TR 36.942 / 38.901 (ตรงกับ antenna_gain_db ใน Python)
//   A_H(φ) = -min(12 (φ/φ3dB)², Am)
//   A_V(θ) = -min(12 ((θ-tilt)/θ3dB)², SLAv)       θ = มุมก้มจากแนวราบ (+ = ต่ำกว่าแนวราบ)
//   G = Gmax - min(-(A_H + A_V), Am)               (ถ้าไม่ใช้แนวตั้ง G = Gmax + A_H)
// Orientation วัดแบบ ns-3: องศาจากแกน x ทวนเข็มนาฬิกา (= 90° - azimuth ภูมิศาสตร์)
// =====================================================================================
namespace ns3
{

class CellsiteSectorAntenna : public AntennaModel
{
  public:
    static TypeId GetTypeId();
    double GetGainDb(Angles a) override;

  private:
    double m_orientationDeg{0.0};
    double m_tiltDeg{0.0};
    double m_hBeamwidthDeg{65.0};
    double m_vBeamwidthDeg{10.0};
    double m_maxAttenuationDb{20.0};
    double m_slaVDb{20.0};
    double m_maxGainDbi{15.0};
    bool m_useVertical{false};
};

NS_OBJECT_ENSURE_REGISTERED(CellsiteSectorAntenna);

TypeId
CellsiteSectorAntenna::GetTypeId()
{
    static TypeId tid =
        TypeId("ns3::CellsiteSectorAntenna")
            .SetParent<AntennaModel>()
            .SetGroupName("Antenna")
            .AddConstructor<CellsiteSectorAntenna>()
            .AddAttribute("Orientation",
                          "boresight (deg จากแกน x ทวนเข็ม)",
                          DoubleValue(0.0),
                          MakeDoubleAccessor(&CellsiteSectorAntenna::m_orientationDeg),
                          MakeDoubleChecker<double>(-360.0, 360.0))
            .AddAttribute("Tilt",
                          "downtilt (deg, + = ก้มลง)",
                          DoubleValue(0.0),
                          MakeDoubleAccessor(&CellsiteSectorAntenna::m_tiltDeg),
                          MakeDoubleChecker<double>(-90.0, 90.0))
            .AddAttribute("HorizontalBeamwidth",
                          "φ3dB (deg)",
                          DoubleValue(65.0),
                          MakeDoubleAccessor(&CellsiteSectorAntenna::m_hBeamwidthDeg),
                          MakeDoubleChecker<double>(1.0, 360.0))
            .AddAttribute("VerticalBeamwidth",
                          "θ3dB (deg)",
                          DoubleValue(10.0),
                          MakeDoubleAccessor(&CellsiteSectorAntenna::m_vBeamwidthDeg),
                          MakeDoubleChecker<double>(1.0, 180.0))
            .AddAttribute("MaxAttenuation",
                          "Am (dB)",
                          DoubleValue(20.0),
                          MakeDoubleAccessor(&CellsiteSectorAntenna::m_maxAttenuationDb),
                          MakeDoubleChecker<double>(0.0))
            .AddAttribute("SlaV",
                          "SLAv (dB)",
                          DoubleValue(20.0),
                          MakeDoubleAccessor(&CellsiteSectorAntenna::m_slaVDb),
                          MakeDoubleChecker<double>(0.0))
            .AddAttribute("MaxGain",
                          "gain ที่ boresight (dBi)",
                          DoubleValue(15.0),
                          MakeDoubleAccessor(&CellsiteSectorAntenna::m_maxGainDbi),
                          MakeDoubleChecker<double>())
            .AddAttribute("UseVertical",
                          "ใช้ pattern แนวตั้ง (tilt)",
                          BooleanValue(false),
                          MakeBooleanAccessor(&CellsiteSectorAntenna::m_useVertical),
                          MakeBooleanChecker());
    return tid;
}

double
CellsiteSectorAntenna::GetGainDb(Angles a)
{
    double phi = RadiansToDegrees(a.GetAzimuth()) - m_orientationDeg;
    phi = std::fmod(std::fmod(phi + 180.0, 360.0) + 360.0, 360.0) - 180.0; // [-180, 180)
    double ah = -std::min(12.0 * std::pow(phi / m_hBeamwidthDeg, 2), m_maxAttenuationDb);
    double att = ah;
    if (m_useVertical)
    {
        double thetaDown = RadiansToDegrees(a.GetInclination()) - 90.0; // inclination วัดจากแกน z
        double av = -std::min(12.0 * std::pow((thetaDown - m_tiltDeg) / m_vBeamwidthDeg, 2), m_slaVDb);
        att = -std::min(-(ah + av), m_maxAttenuationDb);
    }
    return m_maxGainDbi + att;
}

} // namespace ns3

// =====================================================================================
// อ่าน CSV (บรรทัดแรก = หัวตาราง) -> map ชื่อคอลัมน์ -> ค่า (string)
// =====================================================================================
using Row = std::map<std::string, std::string>;

static std::vector<Row>
ReadCsv(const std::string& path)
{
    std::ifstream f(path);
    NS_ABORT_MSG_IF(!f.is_open(), "เปิดไฟล์ไม่ได้: " << path);
    auto split = [](const std::string& line) {
        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, ','))
        {
            c.erase(std::remove(c.begin(), c.end(), '\r'), c.end());
            cols.push_back(c);
        }
        return cols;
    };
    std::string line;
    std::getline(f, line);
    auto header = split(line);
    std::vector<Row> rows;
    while (std::getline(f, line))
    {
        if (line.empty() || line == "\r")
        {
            continue;
        }
        auto cols = split(line);
        Row r;
        for (size_t k = 0; k < header.size() && k < cols.size(); ++k)
        {
            r[header[k]] = cols[k];
        }
        rows.push_back(r);
    }
    return rows;
}

static double
Num(const Row& r, const std::string& key, double dflt = std::numeric_limits<double>::quiet_NaN())
{
    auto it = r.find(key);
    if (it == r.end() || it->second.empty())
    {
        NS_ABORT_MSG_IF(std::isnan(dflt), "ไม่มีคอลัมน์ " << key);
        return dflt;
    }
    return std::stod(it->second);
}

// =====================================================================================
// ค่าตั้งต้นที่ทั้งสองโหมดใช้ร่วมกัน
// =====================================================================================
struct Params
{
    std::string sitesPath = "sites.csv";
    std::string uesPath = "ues.csv";
    std::string powersPath = "powers.csv";
    std::string outPath = "";
    std::string gainInPath = "";      // lte: ใช้ gain จากไฟล์แทน propagation ของ ns-3
    std::string scenario = "UMa";     // UMa | UMi | RMa
    std::string condition = "nlos";   // nlos | los | random (ตามความน่าจะเป็น LOS ของ 3GPP)
    double frequency = 2e9;           // Hz
    bool shadowing = false;
    double maxGainDbi = 15.0;
    double hBeamwidthDeg = 65.0;
    double vBeamwidthDeg = 10.0;
    double maxAttenuationDb = 20.0;
    double slaVDb = 20.0;
    bool useVertical = false;
    uint32_t seed = 1;
    // lte และ noise
    uint16_t nRb = 50;
    double noiseFigureDb = 9.0;
    double simTime = 0.4;   // s
    double warmup = 0.1;    // s ไม่นับ SINR ช่วงแรก (ระหว่างเชื่อมต่อ)
};

static void
ChooseModels(const Params& p, TypeId& lossType, Ptr<ChannelConditionModel>& cond)
{
    if (p.scenario == "UMa")
    {
        lossType = ThreeGppUmaPropagationLossModel::GetTypeId();
        cond = CreateObject<ThreeGppUmaChannelConditionModel>();
    }
    else if (p.scenario == "UMi")
    {
        lossType = ThreeGppUmiStreetCanyonPropagationLossModel::GetTypeId();
        cond = CreateObject<ThreeGppUmiStreetCanyonChannelConditionModel>();
    }
    else if (p.scenario == "RMa")
    {
        lossType = ThreeGppRmaPropagationLossModel::GetTypeId();
        cond = CreateObject<ThreeGppRmaChannelConditionModel>();
    }
    else
    {
        NS_FATAL_ERROR("--scenario ไม่รู้จัก: " << p.scenario << " (UMa | UMi | RMa)");
    }
    if (p.condition == "los")
    {
        cond = CreateObject<AlwaysLosChannelConditionModel>();
    }
    else if (p.condition == "nlos")
    {
        cond = CreateObject<NeverLosChannelConditionModel>();
    }
    else if (p.condition != "random")
    {
        NS_FATAL_ERROR("--condition ไม่รู้จัก: " << p.condition << " (nlos | los | random)");
    }
}

static Ptr<CellsiteSectorAntenna>
MakeAntenna(const Params& p, double orientationDeg, double tiltDeg)
{
    auto ant = CreateObject<CellsiteSectorAntenna>();
    ant->SetAttribute("Orientation", DoubleValue(orientationDeg));
    ant->SetAttribute("Tilt", DoubleValue(tiltDeg));
    ant->SetAttribute("HorizontalBeamwidth", DoubleValue(p.hBeamwidthDeg));
    ant->SetAttribute("VerticalBeamwidth", DoubleValue(p.vBeamwidthDeg));
    ant->SetAttribute("MaxAttenuation", DoubleValue(p.maxAttenuationDb));
    ant->SetAttribute("SlaV", DoubleValue(p.slaVDb));
    ant->SetAttribute("MaxGain", DoubleValue(p.maxGainDbi));
    ant->SetAttribute("UseVertical", BooleanValue(p.useVertical));
    return ant;
}

// path loss ของ 3GPP: การเรียกครั้งแรกของแต่ละลิงก์เก็บ shadowing แบบ displacement = 0
// ค่าคงที่จะได้ตั้งแต่ครั้งที่ 2 (โหนดไม่เคลื่อนที่) จึงเรียกสองครั้งแล้วใช้ค่าหลัง
static double
StableRxDbm(Ptr<PropagationLossModel> loss, Ptr<MobilityModel> a, Ptr<MobilityModel> b)
{
    loss->CalcRxPower(0.0, a, b);
    return loss->CalcRxPower(0.0, a, b);
}

// ns-3 รุ่นใหม่ (เช่น GetO2iVehicularLoss) อ่าน Node จาก MobilityModel จึงต้องผูก mobility กับ Node เสมอ
static Ptr<MobilityModel>
MakeMobility(double x, double y, double z)
{
    auto node = CreateObject<Node>();
    auto m = CreateObject<ConstantPositionMobilityModel>();
    m->SetPosition(Vector(x, y, z));
    node->AggregateObject(m);
    return m;
}

static int
IsLos(Ptr<ChannelConditionModel> cond, Ptr<MobilityModel> a, Ptr<MobilityModel> b)
{
    if (!cond)
    {
        return -1;
    }
    auto c = cond->GetChannelCondition(a, b);
    return c->IsLos() ? 1 : 0;
}

// =====================================================================================
// noise ของ UE แบบ LTE (โหมด noise และเขียนพ่วงกับโหมด gain)
//   LteUePhy สร้าง noise PSD ด้วย CreateNoisePowerSpectralDensity(dlEarfcn, dlBandwidth, noiseFigure)
//   ที่นี่เรียกฟังก์ชันเดียวกัน แล้วรวม (Integral) ทุก RB -> noise power (W) ที่ใช้ในตัวหารของ SINR
// =====================================================================================
static const uint32_t kDlEarfcn = 100; // DlEarfcn ค่าตั้งต้นของ LteEnbNetDevice (โหมด lte ไม่ได้เปลี่ยน)

static void
WriteNoise(const Params& p, const std::string& path)
{
    Ptr<SpectrumValue> psd =
        LteSpectrumValueHelper::CreateNoisePowerSpectralDensity(kDlEarfcn, p.nRb, p.noiseFigureDb);
    double noiseW = Integral(*psd);
    std::ofstream o(path);
    o << "noise_w,noise_dbm,n_rb,noise_figure_db,earfcn,bandwidth_hz\n" << std::setprecision(12);
    o << noiseW << "," << 10.0 * std::log10(noiseW) + 30.0 << "," << p.nRb << "," << p.noiseFigureDb << ","
      << kDlEarfcn << "," << p.nRb * 180e3 << "\n";
    o.close();
    std::cout << "[cellsite-ns3] noise: " << path << " (" << 10.0 * std::log10(noiseW) + 30.0 << " dBm, "
              << p.nRb << " RB, NF " << p.noiseFigureDb << " dB)" << std::endl;
}

// =====================================================================================
// โหมด gain
// =====================================================================================
static int
RunGain(const Params& p)
{
    TypeId lossType;
    Ptr<ChannelConditionModel> cond;
    ChooseModels(p, lossType, cond);
    ObjectFactory f;
    f.SetTypeId(lossType);
    auto loss = f.Create<ThreeGppPropagationLossModel>();
    loss->SetAttribute("Frequency", DoubleValue(p.frequency));
    loss->SetAttribute("ShadowingEnabled", BooleanValue(p.shadowing));
    loss->SetChannelConditionModel(cond);
    // ns-3 รุ่นใหม่เตรียมตัวแปรสุ่ม/สนาม spatial ใน DoInitialize — ต้องเรียกก่อน CalcRxPower
    cond->Initialize();
    loss->Initialize();

    // sector ของ site เดียวกันใช้ MobilityModel ตัวเดียวกัน -> LOS/shadowing เหมือนกันทั้ง site
    struct SectorInfo
    {
        int id;
        Ptr<MobilityModel> mob;
        Ptr<CellsiteSectorAntenna> ant;
    };

    std::map<std::string, Ptr<MobilityModel>> siteMob;
    std::vector<SectorInfo> sectors;
    for (const auto& r : ReadCsv(p.sitesPath))
    {
        const std::string site = r.at("site_id");
        if (!siteMob.count(site))
        {
            siteMob[site] = MakeMobility(Num(r, "x"), Num(r, "y"), Num(r, "z"));
        }
        sectors.push_back({static_cast<int>(Num(r, "sector_id")),
                           siteMob[site],
                           MakeAntenna(p, Num(r, "orientation_deg_ns3"), Num(r, "tilt_deg", 0.0))});
    }

    std::vector<std::pair<int, Ptr<MobilityModel>>> ues;
    for (const auto& r : ReadCsv(p.uesPath))
    {
        ues.emplace_back(static_cast<int>(Num(r, "ue_id")),
                         MakeMobility(Num(r, "x"), Num(r, "y"), Num(r, "z", 1.5)));
    }

    std::string out = p.outPath.empty() ? "gain.csv" : p.outPath;
    std::ofstream o(out);
    o << "ue_id,sector_id,gain_db,los\n" << std::setprecision(10);
    for (auto& [ueId, ueMob] : ues)
    {
        for (auto& s : sectors)
        {
            double rxDbm = StableRxDbm(loss, s.mob, ueMob); // ส่ง 0 dBm -> ได้ -(path loss) [+ shadowing]
            double g = s.ant->GetGainDb(Angles(ueMob->GetPosition(), s.mob->GetPosition()));
            o << ueId << "," << s.id << "," << rxDbm + g << "," << IsLos(cond, s.mob, ueMob) << "\n";
        }
    }
    o.close();
    std::cout << "[cellsite-ns3] gain: " << out << " (" << ues.size() << " UE x " << sectors.size()
              << " sector, " << p.scenario << "/" << p.condition << ")" << std::endl;
    WriteNoise(p, "noise.csv");
    Simulator::Destroy();
    return 0;
}

// =====================================================================================
// โหมด lte
// =====================================================================================
struct SinrAcc
{
    uint16_t expectedCell = 0;
    uint16_t lastCell = 0;
    uint64_t n = 0;
    double sumSinr = 0.0; // เชิงเส้น
    double minSinr = std::numeric_limits<double>::infinity();
    double maxSinr = 0.0;
    double sumRsrp = 0.0; // W
};

static std::vector<SinrAcc> g_acc;
static double g_warmup = 0.1;

static void
OnRsrpSinr(uint32_t ue, uint16_t cellId, uint16_t rnti, double rsrp, double sinr, uint8_t cc)
{
    if (Simulator::Now().GetSeconds() < g_warmup)
    {
        return;
    }
    auto& a = g_acc[ue];
    a.lastCell = cellId;
    if (cellId != a.expectedCell)
    {
        return;
    }
    a.n++;
    a.sumSinr += sinr;
    a.minSinr = std::min(a.minSinr, sinr);
    a.maxSinr = std::max(a.maxSinr, sinr);
    a.sumRsrp += rsrp;
}

static int
RunLte(const Params& p)
{
    g_warmup = p.warmup;
    auto siteRows = ReadCsv(p.sitesPath);
    auto ueRows = ReadCsv(p.uesPath);
    std::map<int, double> powerDbm;
    for (const auto& r : ReadCsv(p.powersPath))
    {
        powerDbm[static_cast<int>(Num(r, "sector_id"))] = Num(r, "power_dbm");
    }

    // ---- ค่าระบบ LTE ----
    Config::SetDefault("ns3::LteEnbNetDevice::DlBandwidth", UintegerValue(p.nRb));
    Config::SetDefault("ns3::LteEnbNetDevice::UlBandwidth", UintegerValue(p.nRb));
    Config::SetDefault("ns3::LteUePhy::NoiseFigure", DoubleValue(p.noiseFigureDb));
    Config::SetDefault("ns3::LteUePhy::EnableRlfDetection", BooleanValue(false)); // ไม่ตัดการเชื่อมต่อเมื่อ SINR ต่ำ
    Config::SetDefault("ns3::LteEnbRrc::SrsPeriodicity", UintegerValue(320));     // รองรับ UE จำนวนมากต่อ cell
    // SINR จากช่องควบคุม (PDCCH): ทุก cell ส่งเต็มแบนด์ทุก subframe = interference เต็มโหลด
    // ซึ่งตรงกับสมมติฐานของโจทย์ (ทุก sector รบกวนด้วยกำลังส่งที่ตั้งไว้)
    Config::SetDefault("ns3::LteHelper::UsePdschForCqiGeneration", BooleanValue(false));

    Ptr<LteHelper> lte = CreateObject<LteHelper>();
    TypeId lossType;
    Ptr<ChannelConditionModel> cond;
    const bool fromFile = !p.gainInPath.empty();
    if (fromFile)
    {
        lte->SetPathlossModelType(MatrixPropagationLossModel::GetTypeId());
    }
    else
    {
        ChooseModels(p, lossType, cond);
        lte->SetPathlossModelType(lossType);
        lte->SetPathlossModelAttribute("ChannelConditionModel", PointerValue(cond));
        lte->SetPathlossModelAttribute("ShadowingEnabled", BooleanValue(p.shadowing));
    }
    lte->SetEnbAntennaModelType("ns3::CellsiteSectorAntenna");
    lte->SetEnbAntennaModelAttribute("HorizontalBeamwidth", DoubleValue(p.hBeamwidthDeg));
    lte->SetEnbAntennaModelAttribute("VerticalBeamwidth", DoubleValue(p.vBeamwidthDeg));
    lte->SetEnbAntennaModelAttribute("MaxAttenuation", DoubleValue(p.maxAttenuationDb));
    lte->SetEnbAntennaModelAttribute("SlaV", DoubleValue(p.slaVDb));
    lte->SetEnbAntennaModelAttribute("MaxGain", DoubleValue(p.maxGainDbi));
    lte->SetEnbAntennaModelAttribute("UseVertical", BooleanValue(p.useVertical));

    // ---- eNB: 1 sector = 1 eNB (cell) ----
    NodeContainer enbNodes;
    enbNodes.Create(siteRows.size());
    MobilityHelper mob;
    mob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mob.Install(enbNodes);
    NetDeviceContainer enbDevs;
    std::map<int, uint32_t> devBySector; // sector_id -> ลำดับใน enbDevs
    for (uint32_t i = 0; i < siteRows.size(); ++i)
    {
        const auto& r = siteRows[i];
        enbNodes.Get(i)->GetObject<MobilityModel>()->SetPosition(
            Vector(Num(r, "x"), Num(r, "y"), Num(r, "z")));
        lte->SetEnbAntennaModelAttribute("Orientation", DoubleValue(Num(r, "orientation_deg_ns3")));
        lte->SetEnbAntennaModelAttribute("Tilt", DoubleValue(Num(r, "tilt_deg", 0.0)));
        enbDevs.Add(lte->InstallEnbDevice(NodeContainer(enbNodes.Get(i))));
        devBySector[static_cast<int>(Num(r, "sector_id"))] = i;
    }
    // LteHelper ตั้งความถี่ของ path loss จาก EARFCN — ตั้งทับให้ตรงกับ channel.frequency_ghz
    Ptr<PropagationLossModel> dlLoss = lte->GetDownlinkSpectrumChannel()->GetPropagationLossModel();
    if (!fromFile)
    {
        dlLoss->SetAttribute("Frequency", DoubleValue(p.frequency));
    }

    std::ofstream cellsOut("cells.csv");
    cellsOut << "sector_id,cell_id,tx_power_dbm\n";
    for (auto& [sid, i] : devBySector)
    {
        auto enb = enbDevs.Get(i)->GetObject<LteEnbNetDevice>();
        NS_ABORT_MSG_IF(!powerDbm.count(sid), "powers.csv ไม่มี sector_id " << sid);
        enb->GetPhy()->SetTxPower(powerDbm[sid]);
        cellsOut << sid << "," << enb->GetCellId() << "," << powerDbm[sid] << "\n";
    }
    cellsOut.close();

    // ---- UE: วางตามจุดทดสอบ, ผูกกับ serving sector ที่ optimizer ใช้ ----
    NodeContainer ueNodes;
    ueNodes.Create(ueRows.size());
    mob.Install(ueNodes);
    for (uint32_t u = 0; u < ueRows.size(); ++u)
    {
        const auto& r = ueRows[u];
        ueNodes.Get(u)->GetObject<MobilityModel>()->SetPosition(
            Vector(Num(r, "x"), Num(r, "y"), Num(r, "z", 1.5)));
    }
    NetDeviceContainer ueDevs = lte->InstallUeDevice(ueNodes);
    g_acc.assign(ueRows.size(), SinrAcc());
    for (uint32_t u = 0; u < ueRows.size(); ++u)
    {
        int serving = static_cast<int>(Num(ueRows[u], "serving_sector"));
        NS_ABORT_MSG_IF(!devBySector.count(serving), "serving_sector " << serving << " ไม่มีใน sites.csv");
        auto enbDev = enbDevs.Get(devBySector[serving]);
        g_acc[u].expectedCell = enbDev->GetObject<LteEnbNetDevice>()->GetCellId();
        lte->Attach(ueDevs.Get(u), enbDev);
        ueDevs.Get(u)->GetObject<LteUeNetDevice>()->GetPhy()->TraceConnectWithoutContext(
            "ReportCurrentCellRsrpSinr",
            MakeBoundCallback(&OnRsrpSinr, u));
    }
    lte->ActivateDataRadioBearer(ueDevs, EpsBearer(EpsBearer::NGBR_VIDEO_TCP_DEFAULT));

    // ---- --gainIn: loss ของแต่ละคู่ = -(gain_db - antenna eNB - antenna UE) ใส่ทั้ง DL และ UL ----
    if (fromFile)
    {
        auto dl = DynamicCast<MatrixPropagationLossModel>(dlLoss);
        auto ul = DynamicCast<MatrixPropagationLossModel>(
            lte->GetUplinkSpectrumChannel()->GetPropagationLossModel());
        NS_ABORT_MSG_IF(!dl || !ul, "ไม่พบ MatrixPropagationLossModel ในช่องสัญญาณ LTE");
        dl->SetDefaultLoss(400.0);
        ul->SetDefaultLoss(400.0);
        std::map<int, uint32_t> ueIndex;
        for (uint32_t u = 0; u < ueRows.size(); ++u)
        {
            ueIndex[static_cast<int>(Num(ueRows[u], "ue_id"))] = u;
        }
        size_t nSet = 0;
        for (const auto& r : ReadCsv(p.gainInPath))
        {
            int uid = static_cast<int>(Num(r, "ue_id"));
            int sid = static_cast<int>(Num(r, "sector_id"));
            if (!ueIndex.count(uid) || !devBySector.count(sid))
            {
                continue;
            }
            auto ue = ueDevs.Get(ueIndex[uid])->GetObject<LteUeNetDevice>();
            auto enb = enbDevs.Get(devBySector[sid])->GetObject<LteEnbNetDevice>();
            auto ueMob = ue->GetNode()->GetObject<MobilityModel>();
            auto enbMob = enb->GetNode()->GetObject<MobilityModel>();
            auto enbAnt = DynamicCast<AntennaModel>(enb->GetPhy()->GetDlSpectrumPhy()->GetAntenna());
            auto ueAnt = DynamicCast<AntennaModel>(ue->GetPhy()->GetDlSpectrumPhy()->GetAntenna());
            double antDb = 0.0;
            if (enbAnt)
            {
                antDb += enbAnt->GetGainDb(Angles(ueMob->GetPosition(), enbMob->GetPosition()));
            }
            if (ueAnt)
            {
                antDb += ueAnt->GetGainDb(Angles(enbMob->GetPosition(), ueMob->GetPosition()));
            }
            double lossDb = -(Num(r, "gain_db") - antDb);
            dl->SetLoss(enbMob, ueMob, lossDb, true);
            ul->SetLoss(ueMob, enbMob, lossDb, true);
            ++nSet;
        }
        NS_ABORT_MSG_IF(nSet != ueRows.size() * siteRows.size(),
                        p.gainInPath << " มี gain " << nSet << " คู่ ต้องมีครบ "
                                     << ueRows.size() * siteRows.size());
    }

    // ---- gain ที่ช่องสัญญาณ LTE ใช้จริง (antenna eNB + antenna UE + propagation) ----
    {
        std::ofstream g("gain_lte.csv");
        g << "ue_id,sector_id,gain_db,los\n" << std::setprecision(10);
        for (uint32_t u = 0; u < ueDevs.GetN(); ++u)
        {
            auto ue = ueDevs.Get(u)->GetObject<LteUeNetDevice>();
            auto ueMob = ue->GetNode()->GetObject<MobilityModel>();
            auto ueAnt = DynamicCast<AntennaModel>(ue->GetPhy()->GetDlSpectrumPhy()->GetAntenna());
            for (auto& [sid, i] : devBySector)
            {
                auto enb = enbDevs.Get(i)->GetObject<LteEnbNetDevice>();
                auto enbMob = enb->GetNode()->GetObject<MobilityModel>();
                auto enbAnt = DynamicCast<AntennaModel>(enb->GetPhy()->GetDlSpectrumPhy()->GetAntenna());
                double gain = StableRxDbm(dlLoss, enbMob, ueMob);
                if (enbAnt)
                {
                    gain += enbAnt->GetGainDb(Angles(ueMob->GetPosition(), enbMob->GetPosition()));
                }
                if (ueAnt)
                {
                    gain += ueAnt->GetGainDb(Angles(enbMob->GetPosition(), ueMob->GetPosition()));
                }
                g << Num(ueRows[u], "ue_id") << "," << sid << "," << gain << ","
                  << IsLos(cond, enbMob, ueMob) << "\n";
            }
        }
    }

    Simulator::Stop(Seconds(p.simTime));
    Simulator::Run();

    std::string out = p.outPath.empty() ? "sinr.csv" : p.outPath;
    std::ofstream o(out);
    o << "ue_id,serving_sector,cell_id,n_samples,sinr_db,sinr_db_min,sinr_db_max,rsrp_dbm\n"
      << std::setprecision(10);
    auto db = [](double v) { return 10.0 * std::log10(v); };
    int missing = 0;
    for (uint32_t u = 0; u < g_acc.size(); ++u)
    {
        const auto& a = g_acc[u];
        o << Num(ueRows[u], "ue_id") << "," << Num(ueRows[u], "serving_sector") << "," << a.expectedCell
          << "," << a.n << ",";
        if (a.n == 0)
        {
            ++missing;
            o << ",,,\n";
            continue;
        }
        o << db(a.sumSinr / a.n) << "," << db(a.minSinr) << "," << db(a.maxSinr) << ","
          << db(a.sumRsrp / a.n) + 30.0 << "\n";
    }
    o.close();
    std::cout << "[cellsite-ns3] lte: " << out << " (" << ueRows.size() << " UE, " << siteRows.size()
              << " cell, " << p.simTime << " s, UE ที่ไม่มีค่า SINR: " << missing << ")" << std::endl;
    Simulator::Destroy();
    return 0;
}

int
main(int argc, char* argv[])
{
    Params p;
    std::string mode = "gain";
    CommandLine cmd(__FILE__);
    cmd.AddValue("mode", "gain | lte | noise", mode);
    cmd.AddValue("sites", "sites.csv", p.sitesPath);
    cmd.AddValue("ues", "ues.csv", p.uesPath);
    cmd.AddValue("powers", "powers.csv (mode=lte)", p.powersPath);
    cmd.AddValue("gainIn", "gain_in.csv: ใช้ gain จากไฟล์แทน propagation ของ ns-3 (mode=lte)", p.gainInPath);
    cmd.AddValue("out", "ไฟล์ผล (ค่าตั้งต้น gain.csv / sinr.csv)", p.outPath);
    cmd.AddValue("scenario", "UMa | UMi | RMa", p.scenario);
    cmd.AddValue("condition", "nlos | los | random", p.condition);
    cmd.AddValue("frequency", "ความถี่พาหะ (Hz)", p.frequency);
    cmd.AddValue("shadowing", "เปิด shadowing ของ 3GPP", p.shadowing);
    cmd.AddValue("maxGainDbi", "gain สายอากาศที่ boresight (dBi)", p.maxGainDbi);
    cmd.AddValue("beamwidthDeg", "φ3dB แนวนอน (deg)", p.hBeamwidthDeg);
    cmd.AddValue("vBeamwidthDeg", "θ3dB แนวตั้ง (deg)", p.vBeamwidthDeg);
    cmd.AddValue("maxAttenuationDb", "Am (dB)", p.maxAttenuationDb);
    cmd.AddValue("slaVDb", "SLAv (dB)", p.slaVDb);
    cmd.AddValue("useVertical", "ใช้ pattern แนวตั้ง/tilt", p.useVertical);
    cmd.AddValue("seed", "RNG seed", p.seed);
    cmd.AddValue("nRb", "จำนวน resource block (6/15/25/50/75/100)", p.nRb);
    cmd.AddValue("noiseFigure", "noise figure ของ UE (dB)", p.noiseFigureDb);
    cmd.AddValue("simTime", "เวลาจำลอง (s)", p.simTime);
    cmd.AddValue("warmup", "ไม่นับ SINR ก่อนเวลานี้ (s)", p.warmup);
    cmd.Parse(argc, argv);
    RngSeedManager::SetSeed(std::max<uint32_t>(p.seed, 1));

    if (mode == "gain")
    {
        return RunGain(p);
    }
    if (mode == "lte")
    {
        return RunLte(p);
    }
    if (mode == "noise")
    {
        WriteNoise(p, p.outPath.empty() ? "noise.csv" : p.outPath);
        return 0;
    }
    NS_FATAL_ERROR("--mode ไม่รู้จัก: " << mode << " (gain | lte | noise)");
}
