// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#ifndef PROPAGON_PARTNER_H
#define PROPAGON_PARTNER_H

#include "propagon-client.h"

#include "ns3/mobility-model.h"
#include "ns3/simulator.h"

#include <map>
#include <memory>

namespace ns3
{

/**
 * @ingroup propagon
 *
 * The connection of this simulation to Propagon. All models share it. It
 * begins when the first of them needs it and ends with Simulator::Destroy.
 */
class PropagonPartner
{
  public:
    /// The one connection.
    static PropagonPartner& Get();

    /// Call Propagon; an error on either side ends the simulation.
    template <typename F>
    auto Ask(F question) -> decltype(question())
    {
        try
        {
            return question();
        }
        catch (const std::exception& e)
        {
            Fail(e.what());
        }
    }

    /// The connection itself, for calls within Ask().
    propagon::Client& Client();

    /// Gain and delay between two nodes now. `frequency`: Hz, 0: that of the
    /// channel of Propagon.
    propagon::Gain Gain(Ptr<const MobilityModel> a, Ptr<const MobilityModel> b, double frequency);

    /// The rays from one node to another now.
    std::vector<propagon::Ray> Rays(Ptr<const MobilityModel> a, Ptr<const MobilityModel> b, double frequency);

    /// The number of the node of a mobility model.
    uint32_t Number(Ptr<const MobilityModel> m);

    /// Call this when the simulation ends, before the connection does.
    void AtEnd(Callback<void> last);

  private:
    PropagonPartner();
    [[noreturn]] static void Fail(const std::string& why);
    propagon::Link Link(Ptr<const MobilityModel> a, Ptr<const MobilityModel> b);
    void End();

    std::unique_ptr<propagon::Client> m_client;
    std::unique_ptr<propagon::Memory> m_memory;
    std::map<uint32_t, Ptr<const MobilityModel>> m_nodes; // that asked for a channel
    std::map<const MobilityModel*, uint32_t> m_numbers;
    std::vector<Callback<void>> m_last;
};

} // namespace ns3

#endif // PROPAGON_PARTNER_H
