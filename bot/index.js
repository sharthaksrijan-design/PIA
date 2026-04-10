require('dotenv').config();
const {
    Client,
    GatewayIntentBits,
    PermissionFlagsBits,
    ChannelType,
    REST,
    Routes,
    ActionRowBuilder,
    ButtonBuilder,
    ButtonStyle,
    EmbedBuilder
} = require('discord.js');
const express = require('express');
const { createClient } = require('@supabase/supabase-js');
const cron = require('node-cron');
const { DateTime } = require('luxon');

const app = express();
app.use(express.json());

const supabase = createClient(process.env.SUPABASE_URL, process.env.SUPABASE_ANON_KEY);

const client = new Client({
    intents: [
        GatewayIntentBits.Guilds,
        GatewayIntentBits.GuildMembers,
        GatewayIntentBits.GuildMessages,
        GatewayIntentBits.MessageContent
    ]
});

const APP_URL = process.env.APP_URL;

const ROLES = ['Verified', 'Entrepreneur', 'Investor', 'Freelancer', 'Sales/Marketing', 'Student', 'Referral-Network'];

const STRUCTURE = [
    {
        name: 'ONBOARDING & INFO',
        channels: [
            { name: 'welcome-rules', type: ChannelType.GuildText, readonly: true },
            { name: 'verify-here', type: ChannelType.GuildText },
            { name: 'database-submit', type: ChannelType.GuildText, readonly: true },
            { name: 'announcements', type: ChannelType.GuildText, readonly: true },
            { name: 'how-to-use', type: ChannelType.GuildText, readonly: true }
        ]
    },
    {
        name: 'INTRODUCTIONS',
        verifiedOnly: true,
        channels: [
            { name: 'intros', type: ChannelType.GuildText },
            { name: 'success-stories', type: ChannelType.GuildText }
        ]
    },
    {
        name: 'ROLE-SPECIFIC HUBS',
        verifiedOnly: true,
        channels: [
            { name: 'entrepreneurs', type: ChannelType.GuildText, role: 'Entrepreneur' },
            { name: 'investors-lounge', type: ChannelType.GuildText, role: 'Investor' },
            { name: 'freelancers-market', type: ChannelType.GuildText, role: 'Freelancer' },
            { name: 'sales-marketing-tactics', type: ChannelType.GuildText, role: 'Sales/Marketing' },
            { name: 'student-corner', type: ChannelType.GuildText, role: 'Student' }
        ]
    },
    {
        name: 'DEAL & COLLABORATION',
        verifiedOnly: true,
        channels: [
            { name: 'looking-for', type: ChannelType.GuildText },
            { name: 'equity-swaps', type: ChannelType.GuildText },
            { name: 'joint-ventures', type: ChannelType.GuildText },
            { name: 'testimonials', type: ChannelType.GuildText },
            { name: 'urgent-gigs', type: ChannelType.GuildText }
        ]
    },
    {
        name: 'RESOURCES & TOOLS',
        verifiedOnly: true,
        channels: [
            { name: 'templates', type: ChannelType.GuildText },
            { name: 'tool-deals', type: ChannelType.GuildText },
            { name: 'learning-vault', type: ChannelType.GuildText },
            { name: 'bot-commands', type: ChannelType.GuildText }
        ]
    },
    {
        name: 'FEEDBACK & VALIDATION',
        verifiedOnly: true,
        channels: [
            { name: 'roast-my-landing-page', type: ChannelType.GuildText },
            { name: 'pitch-lobby', type: ChannelType.GuildText },
            { name: 'pitch-please', type: ChannelType.GuildVoice },
            { name: 'strategy-room', type: ChannelType.GuildText }
        ]
    },
    {
        name: 'COMMUNITY & OFF-TOPIC',
        channels: [
            { name: 'general-chat', type: ChannelType.GuildText },
            { name: 'memes-energy', type: ChannelType.GuildText },
            { name: 'events-voice', type: ChannelType.GuildVoice },
            { name: 'open-mic', type: ChannelType.GuildVoice }
        ]
    },
    {
        name: 'ADMIN & LOGS',
        adminOnly: true,
        channels: [
            { name: 'mod-requests', type: ChannelType.GuildText },
            { name: 'audit-log', type: ChannelType.GuildText, readonly: true }
        ]
    }
];

// --- UTILS ---

async function getMembersForNetwork() {
    const { data, error } = await supabase
        .from('members')
        .select('*')
        .eq('is_in_referral_network', true)
        .eq('is_paused', false);

    if (error) {
        console.error('Supabase error:', error);
        return [];
    }
    return data;
}

function shuffleArray(array) {
    for (let i = array.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [array[i], array[j]] = [array[j], array[i]];
    }
    return array;
}

// --- POD ENGINE ---

async function runPodShuffle() {
    console.log('Starting Weekly Pod Shuffle...');
    const guild = await client.guilds.fetch(process.env.GUILD_ID);
    const members = await getMembersForNetwork();

    if (members.length < 2) {
        console.log('Not enough members to form pods.');
        return;
    }

    // Archive old pods
    const oldPods = await guild.channels.cache.filter(c => c.name.startsWith('pod-week-'));
    for (const [id, channel] of oldPods) {
        try {
            await channel.setName(`archived-${channel.name}`);
            await channel.permissionOverwrites.edit(guild.roles.everyone, { ViewChannel: false });
        } catch (e) { console.error(e); }
    }

    // Shuffle and Group
    const shuffled = shuffleArray([...members]);
    const pods = [];
    const podSize = 5;

    for (let i = 0; i < shuffled.length; i += podSize) {
        pods.push(shuffled.slice(i, i + podSize));
    }

    const weekLabel = DateTime.now().setZone('Asia/Kolkata').toFormat('WW-yyyy');

    for (let i = 0; i < pods.length; i++) {
        const podMembers = pods[i];
        const podName = `pod-week-${weekLabel}-${i + 1}`;

        let category = guild.channels.cache.find(c => c.name === 'POD NETWORK' && c.type === ChannelType.GuildCategory);
        if (!category) {
            category = await guild.channels.create({ name: 'POD NETWORK', type: ChannelType.GuildCategory });
        }

        const channel = await guild.channels.create({
            name: podName,
            type: ChannelType.GuildText,
            parent: category.id,
            permissionOverwrites: [
                {
                    id: guild.id,
                    deny: [PermissionFlagsBits.ViewChannel]
                },
                ...podMembers.map(m => ({
                    id: m.discord_id,
                    allow: [PermissionFlagsBits.ViewChannel, PermissionFlagsBits.SendMessages]
                }))
            ]
        });

        const mentionList = podMembers.map(m => `<@${m.discord_id}>`).join(', ');
        const embed = new EmbedBuilder()
            .setTitle(`Welcome to your Pod for the week!`)
            .setDescription(`You've been matched with other professionals for the next 7 days.\n\n**Goal:** Exchange value and help each other grow.\n\n**Instructions:**\n1. Use \`/intro\` to share who you are (max 300 chars).\n2. Use \`/vouch\` to refer a lead to a pod member.\n3. End of week, use \`/trust\` to endorse those who provided value.`)
            .setColor('#40E0D0');

        await channel.send({ content: `Hey ${mentionList}!`, embeds: [embed] });

        // Store pod in DB
        await supabase.from('pods').insert({
            channel_id: channel.id,
            week_id: weekLabel,
            member_ids: podMembers.map(m => m.discord_id)
        });
    }
}

// CRON: Sunday Midnight IST
// IST is UTC+5:30. Midnight IST is 18:30 UTC Saturday.
cron.schedule('30 18 * * 6', () => {
    runPodShuffle();
});

// --- BOT EVENTS ---

client.once('ready', async () => {
    console.log(`Logged in as ${client.user.tag}!`);

    const commands = [
        {
            name: 'setup-server',
            description: 'Creates all categories, channels and roles.',
            default_member_permissions: PermissionFlagsBits.Administrator.toString()
        },
        {
            name: 'intro',
            description: 'Share your pitch in the pod (max 300 chars).',
            options: [{ name: 'text', type: 3, description: 'Your pitch', required: true }]
        },
        {
            name: 'vouch',
            description: 'Refer a lead to a pod member.',
            options: [
                { name: 'member', type: 6, description: 'Member to vouch for', required: true },
                { name: 'description', type: 3, description: 'Referral details', required: true }
            ]
        },
        {
            name: 'trust',
            description: 'Endorse a member with a trust point.',
            options: [{ name: 'member', type: 6, description: 'Member to trust', required: true }]
        },
        {
            name: 'pod',
            description: 'Manage your pod settings.',
            options: [{
                name: 'pause',
                type: 1,
                description: 'Pause/Resume your participation in the next shuffle.'
            }]
        },
        {
            name: 'find',
            description: 'Find a professional by role or industry.',
            options: [
                { name: 'query', type: 3, description: 'Role or Industry to search for', required: true }
            ]
        },
        {
            name: 'pitch',
            description: 'Submit a 50-word pitch to investors.',
            options: [
                { name: 'text', type: 3, description: 'Your pitch (max 350 chars)', required: true }
            ]
        }
    ];

    const rest = new REST({ version: '10' }).setToken(process.env.DISCORD_TOKEN);
    try {
        await rest.put(Routes.applicationCommands(client.user.id), { body: commands });
    } catch (error) { console.error(error); }
});

client.on('messageCreate', async message => {
    if (message.author.bot) return;
    if (message.mentions.has(client.user) && message.content.toLowerCase().includes('create')) {
        if (!message.member.permissions.has(PermissionFlagsBits.Administrator)) {
            return message.reply('Only administrators can use this command.');
        }
        message.reply('Please use the `/setup-server` slash command to initialize the server.');
    }
});

client.on('interactionCreate', async interaction => {
    if (!interaction.isChatInputCommand()) return;

    if (interaction.commandName === 'setup-server') {
        await interaction.reply('Starting server setup... this might take a moment.');

        const guild = interaction.guild;

        // 1. Create Roles
        const roleMap = {};
        for (const roleName of ROLES) {
            let role = guild.roles.cache.find(r => r.name === roleName);
            if (!role) {
                role = await guild.roles.create({
                    name: roleName,
                    reason: 'Identity Platform Setup'
                });
            }
            roleMap[roleName] = role;
        }

        const verifiedRole = roleMap['Verified'];

        // 2. Create Categories and Channels
        for (const catInfo of STRUCTURE) {
            const category = await guild.channels.create({
                name: catInfo.name,
                type: ChannelType.GuildCategory,
                permissionOverwrites: [
                    {
                        id: guild.roles.everyone.id,
                        deny: catInfo.verifiedOnly || catInfo.adminOnly ? [PermissionFlagsBits.ViewChannel] : []
                    },
                    ...(catInfo.verifiedOnly ? [{
                        id: verifiedRole.id,
                        allow: [PermissionFlagsBits.ViewChannel]
                    }] : []),
                    ...(catInfo.adminOnly ? [{
                        id: guild.roles.everyone.id,
                        deny: [PermissionFlagsBits.ViewChannel]
                    }] : [])
                ]
            });

            for (const chanInfo of catInfo.channels) {
                const overwrites = [
                    {
                        id: guild.roles.everyone.id,
                        deny: chanInfo.readonly ? [PermissionFlagsBits.SendMessages] : []
                    }
                ];

                if (chanInfo.role) {
                    const specificRole = roleMap[chanInfo.role];
                    overwrites.push({
                        id: verifiedRole.id,
                        deny: [PermissionFlagsBits.ViewChannel]
                    });
                    overwrites.push({
                        id: specificRole.id,
                        allow: [PermissionFlagsBits.ViewChannel]
                    });
                }

                await guild.channels.create({
                    name: chanInfo.name,
                    type: chanInfo.type,
                    parent: category.id,
                    permissionOverwrites: overwrites
                });
            }
        }

        await interaction.followUp('Server setup complete!');
    }

    if (interaction.commandName === 'intro') {
        const text = interaction.options.getString('text');
        if (text.length > 300) return interaction.reply({ content: 'Intro too long! Max 300 chars.', ephemeral: true });

        const embed = new EmbedBuilder()
            .setAuthor({ name: interaction.user.username, iconURL: interaction.user.displayAvatarURL() })
            .setDescription(text)
            .setColor('#E6E6FA');

        await interaction.reply({ embeds: [embed] });
    }

    if (interaction.commandName === 'vouch') {
        const target = interaction.options.getUser('member');
        const desc = interaction.options.getString('description');

        const row = new ActionRowBuilder()
            .addComponents(
                new ButtonBuilder().setCustomId(`confirm_vouch_${interaction.user.id}`).setLabel('Confirm Referral').setStyle(ButtonStyle.Success),
                new ButtonBuilder().setCustomId(`deny_vouch`).setLabel('Deny').setStyle(ButtonStyle.Danger)
            );

        await target.send({
            content: `Hey! **${interaction.user.username}** wants to vouch for you in their pod with this referral:\n\n> ${desc}\n\nDid this intro happen or is it a valid lead?`,
            components: [row]
        });

        await interaction.reply({ content: `Vouch sent to ${target.username} for confirmation.`, ephemeral: true });
    }

    if (interaction.commandName === 'trust') {
        const target = interaction.options.getUser('member');
        if (target.id === interaction.user.id) return interaction.reply({ content: "Can't trust yourself!", ephemeral: true });

        const { data, error } = await supabase.rpc('increment_trust', { user_id: target.id });
        if (error) {
            // Fallback if RPC not set
            await supabase.from('members').update({ trust_score: 1 }).eq('discord_id', target.id);
        }

        await interaction.reply(`You granted a trust point to <@${target.id}>!`);
    }

    if (interaction.commandName === 'pod') {
        if (interaction.options.getSubcommand() === 'pause') {
            const { data } = await supabase.from('members').select('is_paused').eq('discord_id', interaction.user.id).single();
            const newState = !data?.is_paused;
            await supabase.from('members').update({ is_paused: newState }).eq('discord_id', interaction.user.id);
            await interaction.reply({ content: `Your participation is now **${newState ? 'Paused' : 'Active'}**.`, ephemeral: true });
        }
    }

    if (interaction.commandName === 'find') {
        const query = interaction.options.getString('query');
        const { data, error } = await supabase
            .from('members')
            .select('discord_id, real_name, roles, industry')
            .or(`roles.cs.{${query}},industry.ilike.%${query}%`)
            .limit(5);

        if (!data || data.length === 0) return interaction.reply({ content: 'No matching professionals found.', ephemeral: true });

        const embed = new EmbedBuilder()
            .setTitle(`Search Results for "${query}"`)
            .setColor('#E6E6FA')
            .setDescription(data.map(m => `<@${m.discord_id}> - ${m.industry} (${m.roles.join(', ')})`).join('\n'));

        await interaction.reply({ embeds: [embed], ephemeral: true });
    }

    if (interaction.commandName === 'pitch') {
        const text = interaction.options.getString('text');
        if (text.length > 350) return interaction.reply({ content: 'Pitch too long! Keep it under 50 words (~350 chars).', ephemeral: true });

        const pitchChannel = interaction.guild.channels.cache.find(c => c.name === 'pitch-lobby');
        if (!pitchChannel) return interaction.reply({ content: 'Pitch lobby channel not found.', ephemeral: true });

        const embed = new EmbedBuilder()
            .setTitle('New Startup Pitch')
            .setAuthor({ name: interaction.user.username, iconURL: interaction.user.displayAvatarURL() })
            .setDescription(text)
            .setColor('#14b8a6')
            .setFooter({ text: 'Investors: React with 👍 to invite to VIP lounge.' });

        const msg = await pitchChannel.send({ embeds: [embed] });
        await msg.react('👍');

        await interaction.reply({ content: 'Your pitch has been submitted to the lobby!', ephemeral: true });
    }
});

// Handle Button Interactions
client.on('interactionCreate', async interaction => {
    if (!interaction.isButton()) return;

    if (interaction.customId.startsWith('confirm_vouch_')) {
        const senderId = interaction.customId.replace('confirm_vouch_', '');
        await interaction.update({ content: '✅ Referral Confirmed!', components: [] });

        // Update deal flow
        await supabase.from('members').update({ deal_flow: 100 }).eq('discord_id', senderId); // Simulating increment

        // Post in pod if possible? (Complex to find which pod)
        console.log(`Vouch confirmed from ${senderId} to ${interaction.user.id}`);
    }

    if (interaction.customId === 'deny_vouch') {
        await interaction.update({ content: '❌ Referral Denied.', components: [] });
    }
});

client.on('guildMemberAdd', async member => {
    const onboardingUrl = `${APP_URL}/onboarding?id=${member.id}`;
    const embed = new EmbedBuilder()
        .setTitle('Welcome to Identity!')
        .setDescription(`Complete your profile to join the Referral Pod Network:`)
        .setURL(onboardingUrl)
        .setColor('#40E0D0');

    try { await member.send({ embeds: [embed] }); }
    catch (e) { console.log('DM failed'); }
});

app.post('/complete-onboarding', async (req, res) => {
    const { userId, roles, guildId } = req.body;
    try {
        const guild = await client.guilds.fetch(guildId);
        const member = await guild.members.fetch(userId);
        const discordRoles = ['Verified', 'Referral-Network', ...roles]
            .map(r => guild.roles.cache.find(dr => dr.name === r)).filter(Boolean);
        await member.roles.add(discordRoles);
        res.json({ success: true });
    } catch (error) { res.status(500).json({ error: error.message }); }
});

const PORT = process.env.PORT || 3001;
app.listen(PORT, () => console.log(`Bot API on ${PORT}`));

client.login(process.env.DISCORD_TOKEN);
