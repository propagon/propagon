// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#ifndef PROPAGON_CHANNEL_H
#define PROPAGON_CHANNEL_H

#include "propagon-client.h"

#include "ns3/matrix-based-channel-model.h"
#include "ns3/nstime.h"
#include "ns3/propagation-delay-model.h"
#include "ns3/propagation-loss-model.h"
#include "ns3/spectrum-propagation-loss-model.h"

namespace ns3
{

/**
 * @ingroup propagon
 *
 * The path gain of Propagon between two nodes, for every channel that takes a
 * PropagationLossModel (Wi-Fi, LTE, CSMA, spectrum channels). It holds for
 * isotropic antennas with vertical polarization; ns-3 adds the gains of its
 * antennas.
 */
class PropagonPropagationLossModel : public PropagationLossModel
{
  public:
    static TypeId GetTypeId();

  private:
    double DoCalcRxPower(double txPowerDbm, Ptr<MobilityModel> a, Ptr<MobilityModel> b) const override;
    int64_t DoAssignStreams(int64_t stream) override;

    double m_frequency;
};

/**
 * @ingroup propagon
 *
 * The delay of the first path between two nodes.
 */
class PropagonPropagationDelayModel : public PropagationDelayModel
{
  public:
    static TypeId GetTypeId();
    Time GetDelay(Ptr<MobilityModel> a, Ptr<MobilityModel> b) const override;

  private:
    int64_t DoAssignStreams(int64_t stream) override;
};

/**
 * @ingroup propagon
 *
 * The same for wideband signals: all rays with their phases, so the gain
 * depends on the frequency and fades when a node moves. It includes the path
 * loss; use no other loss model with it.
 */
class PropagonSpectrumPropagationLossModel : public SpectrumPropagationLossModel
{
  public:
    static TypeId GetTypeId();

  private:
    Ptr<SpectrumValue> DoCalcRxPowerSpectralDensity(Ptr<const SpectrumSignalParameters> params,
                                                    Ptr<const MobilityModel> a,
                                                    Ptr<const MobilityModel> b) const override;
    int64_t DoAssignStreams(int64_t stream) override;

    double m_frequency;
};

/**
 * @ingroup propagon
 *
 * The channel matrix between two antenna arrays from the rays of Propagon,
 * for ThreeGppSpectrumPropagationLossModel and everything built on it, such
 * as 5G-LENA. It includes the path loss; use no other loss model with it.
 *
 * The phases of the rays change with the motion of the nodes in Propagon, so
 * the Doppler term of ThreeGppSpectrumPropagationLossModel stays zero.
 */
class PropagonChannelModel : public MatrixBasedChannelModel
{
  public:
    static TypeId GetTypeId();

    Ptr<const ChannelMatrix> GetChannel(Ptr<const MobilityModel> aMob,
                                        Ptr<const MobilityModel> bMob,
                                        Ptr<const PhasedArrayModel> aAntenna,
                                        Ptr<const PhasedArrayModel> bAntenna) override;
    Ptr<const ChannelParams> GetParams(Ptr<const MobilityModel> aMob, Ptr<const MobilityModel> bMob) const override;

  private:
    /// The rays between two nodes, kept with the parameters of the clusters.
    struct Params : public ChannelParams
    {
        std::vector<propagon::Ray> rays;
        std::vector<uint32_t> cluster; ///< of every ray, counted from 0
        Vector at[2];                  ///< where the nodes were
    };

    void DoDispose() override;
    Ptr<const Params> Current(Ptr<const MobilityModel> a, Ptr<const MobilityModel> b);
    Ptr<ChannelMatrix> Matrix(Ptr<const Params> params, Ptr<const PhasedArrayModel> s, Ptr<const PhasedArrayModel> u) const;

    double m_frequency;
    Time m_updatePeriod;
    std::map<uint64_t, Ptr<Params>> m_params;
    std::map<uint64_t, Ptr<ChannelMatrix>> m_matrices;
};

} // namespace ns3

#endif // PROPAGON_CHANNEL_H
