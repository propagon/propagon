// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#include "PropagonPropagation.h"

#include "inet/common/ModuleAccess.h"
#include "inet/physicallayer/wireless/common/contract/packetlevel/IRadio.h"
#include "inet/physicallayer/wireless/common/signal/Arrival.h"

namespace propagon
{

using namespace inet;
using namespace inet::physicallayer;

Define_Module(PropagonPropagation);

void
PropagonPropagation::initialize(int stage)
{
    PropagationBase::initialize(stage);
    if (stage == INITSTAGE_LOCAL)
    {
        m_propagon = getModuleFromPar<Propagon>(par("propagonModule"), this);
        m_frequency = par("frequency");
    }
}

const IArrival*
PropagonPropagation::computeArrival(const ITransmission* transmission, IMobility* mobility) const
{
    arrivalComputationCount++;
    const auto a = m_propagon->end(transmission->getTransmitterRadio(), transmission->getTransmitterRadioId(),
                                   transmission->getStartPosition());
    const auto at = mobility->getCurrentPosition();
    const auto turn = mobility->getCurrentAngularPosition();
    const omnetpp::simtime_t delay = m_propagon->gain(a, m_propagon->end(mobility, at), m_frequency).delay;
    return new Arrival(delay, delay, transmission->getStartTime() + delay, transmission->getEndTime() + delay,
                       transmission->getPreambleDuration(), transmission->getHeaderDuration(),
                       transmission->getDataDuration(), at, at, turn, turn);
}

} // namespace propagon
