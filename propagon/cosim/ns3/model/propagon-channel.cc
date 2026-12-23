// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#include "propagon-channel.h"

#include "propagon-partner.h"

#include "ns3/double.h"
#include "ns3/node.h"
#include "ns3/spectrum-signal-parameters.h"

namespace ns3
{

namespace
{

constexpr double NOTHING_DBM = -1000.0; // no way from one node to the other

TypeId
WithFrequency(TypeId tid, Ptr<const AttributeAccessor> accessor)
{
    return tid.AddAttribute("Frequency",
                            "Carrier frequency in Hz; 0: that of the channel in Propagon.",
                            DoubleValue(0.0),
                            accessor,
                            MakeDoubleChecker<double>(0.0));
}

double
Carrier(double frequency)
{
    return frequency > 0 ? frequency : PropagonPartner::Get().Client().fc;
}

} // namespace

// -- path gain ----------------------------------------------------------------

NS_OBJECT_ENSURE_REGISTERED(PropagonPropagationLossModel);

TypeId
PropagonPropagationLossModel::GetTypeId()
{
    static TypeId tid = WithFrequency(TypeId("ns3::PropagonPropagationLossModel")
                                          .SetParent<PropagationLossModel>()
                                          .SetGroupName("Propagon")
                                          .AddConstructor<PropagonPropagationLossModel>(),
                                      MakeDoubleAccessor(&PropagonPropagationLossModel::m_frequency));
    return tid;
}

double
PropagonPropagationLossModel::DoCalcRxPower(double txPowerDbm, Ptr<MobilityModel> a, Ptr<MobilityModel> b) const
{
    const double db = PropagonPartner::Get().Gain(a, b, m_frequency).db;
    return std::isfinite(db) ? txPowerDbm + db : NOTHING_DBM;
}

int64_t
PropagonPropagationLossModel::DoAssignStreams(int64_t)
{
    return 0;
}

NS_OBJECT_ENSURE_REGISTERED(PropagonPropagationDelayModel);

TypeId
PropagonPropagationDelayModel::GetTypeId()
{
    static TypeId tid = TypeId("ns3::PropagonPropagationDelayModel")
                            .SetParent<PropagationDelayModel>()
                            .SetGroupName("Propagon")
                            .AddConstructor<PropagonPropagationDelayModel>();
    return tid;
}

Time
PropagonPropagationDelayModel::GetDelay(Ptr<MobilityModel> a, Ptr<MobilityModel> b) const
{
    return Seconds(PropagonPartner::Get().Gain(a, b, 0.0).delay);
}

int64_t
PropagonPropagationDelayModel::DoAssignStreams(int64_t)
{
    return 0;
}

// -- wideband -----------------------------------------------------------------

NS_OBJECT_ENSURE_REGISTERED(PropagonSpectrumPropagationLossModel);

TypeId
PropagonSpectrumPropagationLossModel::GetTypeId()
{
    static TypeId tid = WithFrequency(TypeId("ns3::PropagonSpectrumPropagationLossModel")
                                          .SetParent<SpectrumPropagationLossModel>()
                                          .SetGroupName("Propagon")
                                          .AddConstructor<PropagonSpectrumPropagationLossModel>(),
                                      MakeDoubleAccessor(&PropagonSpectrumPropagationLossModel::m_frequency));
    return tid;
}

Ptr<SpectrumValue>
PropagonSpectrumPropagationLossModel::DoCalcRxPowerSpectralDensity(Ptr<const SpectrumSignalParameters> params,
                                                                   Ptr<const MobilityModel> a,
                                                                   Ptr<const MobilityModel> b) const
{
    const auto rays = PropagonPartner::Get().Rays(a, b, m_frequency);
    const double fc = Carrier(m_frequency);
    std::map<double, std::complex<double>> taps; // delay -> sum of the rays that share it
    for (const auto& r : rays)
    {
        taps[r.delay] += r.a[0][0];
    }
    auto psd = Copy<SpectrumValue>(params->psd);
    auto value = psd->ValuesBegin();
    for (auto band = psd->ConstBandsBegin(); band != psd->ConstBandsEnd(); ++band, ++value)
    {
        std::complex<double> h = 0;
        if (*value > 0)
        {
            for (const auto& [delay, x] : taps)
            {
                h += x * std::polar(1.0, -2 * M_PI * (band->fc - fc) * delay);
            }
        }
        *value *= std::norm(h);
    }
    return psd;
}

int64_t
PropagonSpectrumPropagationLossModel::DoAssignStreams(int64_t)
{
    return 0;
}

// -- antenna arrays -------------------------------------------------------------

NS_OBJECT_ENSURE_REGISTERED(PropagonChannelModel);

TypeId
PropagonChannelModel::GetTypeId()
{
    static TypeId tid =
        WithFrequency(TypeId("ns3::PropagonChannelModel")
                          .SetParent<MatrixBasedChannelModel>()
                          .SetGroupName("Propagon")
                          .AddConstructor<PropagonChannelModel>()
                          .AddAttribute("UpdatePeriod",
                                        "A matrix is worked out again when a node has moved and this time has passed.",
                                        TimeValue(MilliSeconds(1)),
                                        MakeTimeAccessor(&PropagonChannelModel::m_updatePeriod),
                                        MakeTimeChecker()),
                      MakeDoubleAccessor(&PropagonChannelModel::m_frequency));
    return tid;
}

void
PropagonChannelModel::DoDispose()
{
    m_params.clear();
    m_matrices.clear();
    MatrixBasedChannelModel::DoDispose();
}

Ptr<const PropagonChannelModel::Params>
PropagonChannelModel::Current(Ptr<const MobilityModel> a, Ptr<const MobilityModel> b)
{
    auto& partner = PropagonPartner::Get();
    const uint32_t ids[]{partner.Number(a), partner.Number(b)};
    auto& entry = m_params[GetKey(ids[0], ids[1])];
    const Time now = Simulator::Now();
    if (entry)
    {
        const bool same = entry->m_nodeIds.first == ids[0];
        const bool moved = entry->at[same ? 0 : 1] != a->GetPosition() || entry->at[same ? 1 : 0] != b->GetPosition();
        const bool old = now.GetSeconds() - entry->m_generatedTime.GetSeconds() >= partner.Client().period;
        if (!(old || (moved && now - entry->m_generatedTime >= m_updatePeriod)))
        {
            return entry;
        }
    }
    auto p = Create<Params>();
    p->m_generatedTime = now;
    p->m_nodeIds = {ids[0], ids[1]};
    p->at[0] = a->GetPosition();
    p->at[1] = b->GetPosition();
    p->rays = partner.Rays(a, b, m_frequency);
    std::map<uint32_t, uint32_t> names;
    std::vector<uint32_t> count;
    for (const auto& r : p->rays)
    {
        const auto [it, fresh] = names.emplace(r.cluster, names.size());
        if (fresh)
        {
            p->m_delay.push_back(0);
            count.push_back(0);
        }
        p->cluster.push_back(it->second);
        p->m_delay[it->second] += r.delay;
        ++count[it->second];
    }
    if (count.empty()) // no way at all: a cluster without power
    {
        p->m_delay.push_back(0);
        count.push_back(1);
    }
    const size_t n = count.size();
    for (size_t i = 0; i < n; ++i)
    {
        p->m_delay[i] /= count[i];
    }
    p->m_angle.assign(4, DoubleVector(n, 0.0));
    p->m_cachedAngleSincos.assign(4, std::vector<std::pair<double, double>>(n, {0.0, 0.0})); // no Doppler of ns-3
    p->m_alpha.assign(n, 0.0);
    p->m_D.assign(n, 0.0);
    std::vector<propagon::Ray> strongest(n);
    for (size_t i = 0; i < p->rays.size(); ++i)
    {
        auto& s = strongest[p->cluster[i]];
        if (std::norm(p->rays[i].a[0][0]) >= std::norm(s.a[0][0]))
        {
            s = p->rays[i];
        }
    }
    for (size_t i = 0; i < n; ++i)
    {
        for (const auto& [v, azimuth, zenith] : {std::tuple{strongest[i].doa, AOA_INDEX, ZOA_INDEX},
                                                 std::tuple{strongest[i].dod, AOD_INDEX, ZOD_INDEX}})
        {
            p->m_angle[azimuth][i] = std::atan2(v.y, v.x) * 180 / M_PI;
            p->m_angle[zenith][i] = std::acos(std::clamp(v.z, -1.0, 1.0)) * 180 / M_PI;
        }
    }
    entry = p;
    return entry;
}

Ptr<MatrixBasedChannelModel::ChannelMatrix>
PropagonChannelModel::Matrix(Ptr<const Params> params,
                             Ptr<const PhasedArrayModel> s,
                             Ptr<const PhasedArrayModel> u) const
{
    // What an array makes of a wave from a direction: theta and phi for every element
    auto fields = [](Ptr<const PhasedArrayModel> array, const propagon::Vec& v) {
        const Angles angles(Vector(v.x, v.y, v.z));
        std::vector<std::pair<double, double>> pattern; // (phi, theta) for every polarization
        for (uint8_t p = 0; p < array->GetNumPols(); ++p)
        {
            pattern.push_back(array->GetElementFieldPattern(angles, p));
        }
        std::vector<std::array<std::complex<double>, 2>> out(array->GetNumElems());
        for (size_t i = 0; i < out.size(); ++i)
        {
            const auto at = array->GetElementLocation(i); // in wavelengths
            const auto turn = std::polar(1.0, 2 * M_PI * (at.x * v.x + at.y * v.y + at.z * v.z));
            const auto& [phi, theta] = pattern[array->GetElemPol(i)];
            out[i] = {theta * turn, phi * turn};
        }
        return out;
    };
    const double fc = Carrier(m_frequency);
    const size_t S = s->GetNumElems();
    const size_t U = u->GetNumElems();
    Complex3DVector h(U, S, params->m_delay.size());
    for (size_t i = 0; i < params->rays.size(); ++i)
    {
        const auto& r = params->rays[i];
        const auto c = params->cluster[i];
        // ThreeGppSpectrumPropagationLossModel turns every cluster by its delay times the
        // absolute frequency; the rays have the phase of the carrier already
        const auto carrier = std::polar(1.0, 2 * M_PI * fc * params->m_delay[c]);
        const auto tx = fields(s, r.dod);
        const auto rx = fields(u, r.doa);
        for (size_t k = 0; k < S; ++k)
        {
            const auto theta = carrier * (r.a[0][0] * tx[k][0] + r.a[0][1] * tx[k][1]);
            const auto phi = carrier * (r.a[1][0] * tx[k][0] + r.a[1][1] * tx[k][1]);
            for (size_t m = 0; m < U; ++m)
            {
                h(m, k, c) += rx[m][0] * theta + rx[m][1] * phi;
            }
        }
    }
    auto out = Create<ChannelMatrix>();
    out->m_channel = h;
    out->m_generatedTime = params->m_generatedTime;
    out->m_antennaPair = {s->GetId(), u->GetId()};
    out->m_nodeIds = params->m_nodeIds;
    return out;
}

Ptr<const MatrixBasedChannelModel::ChannelMatrix>
PropagonChannelModel::GetChannel(Ptr<const MobilityModel> aMob,
                                 Ptr<const MobilityModel> bMob,
                                 Ptr<const PhasedArrayModel> aAntenna,
                                 Ptr<const PhasedArrayModel> bAntenna)
{
    const auto params = Current(aMob, bMob);
    auto& entry = m_matrices[GetKey(aAntenna->GetId(), bAntenna->GetId())];
    if (!entry || entry->m_generatedTime != params->m_generatedTime)
    {
        const bool same = params->m_nodeIds.first == PropagonPartner::Get().Number(aMob);
        entry = Matrix(params, same ? aAntenna : bAntenna, same ? bAntenna : aAntenna);
    }
    return entry;
}

Ptr<const MatrixBasedChannelModel::ChannelParams>
PropagonChannelModel::GetParams(Ptr<const MobilityModel> aMob, Ptr<const MobilityModel> bMob) const
{
    auto& partner = PropagonPartner::Get();
    const auto it = m_params.find(GetKey(partner.Number(aMob), partner.Number(bMob)));
    return it == m_params.end() ? nullptr : it->second;
}

} // namespace ns3
